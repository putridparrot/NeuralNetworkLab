using NeuralNetworkLab.Datasets;
using NeuralNetworkLab.Networks;
using NeuralNetworkLab.Training;

namespace NeuralNetworkLab.Core.Tests;

public class MemoryTests
{
    private static readonly ExperimentSpec Forecast = new ExperimentSpec().WithProblem(ProblemKind.Forecast);

    [Fact]
    public void ItReadsOneValueAfterAnother()
    {
        var memory = new Recurrent(2, 1, 1);
        (memory.Weights.Values[0], memory.MemoryWeights.Values[0], memory.Biases.Values[0]) = (1, 0.5f, 0.1f);
        memory.Forward([0.3f, -0.2f, 9]);
        var first = MathF.Tanh(0.3f + 0.1f);
        Assert.Equal([0, first, MathF.Tanh(-0.2f + 0.5f * first + 0.1f)], memory.States);
        Assert.Equal([memory.States[2], 9], memory.Outputs); // the other input goes round it
    }

    [Fact]
    public void LookingFurtherBackAddsNoWeights()
    {
        int Count(int back, int memory) => (Forecast with { Series = SeriesData.Example with { Back = back }, Memory = memory }).Normalised().CreateNetwork().ParameterCount;
        Assert.Equal(Count(6, 8), Count(24, 8));
        Assert.True(Count(6, 0) < Count(24, 0));
    }

    [Fact]
    public void ACopyDoesntChange()
    {
        var network = (Forecast with { Memory = 4 }).CreateNetwork();
        var inputs = DatasetBuilder.Build(Forecast).Test[0].Inputs;
        var copy = network.Clone();
        var before = network.Forward(inputs).ToArray();
        network.Memory!.MemoryWeights.Values[0] += 1;
        Assert.Equal(before, copy.Forward(inputs));
        Assert.Equal(inputs.Length, copy.InputCount);
    }

    [Fact]
    public void ItForecastsAboutAsWellAsSeeingEverythingAtOnce()
    {
        // what the guide, the lesson and the page say, and why: blame hardly gets back past the first year
        var specs = new[] { 0, 8 }.Select(m => (Forecast with { Series = SeriesData.Example with { Back = 24 }, Memory = m }).Normalised()).ToArray();
        var reports = specs.AsParallel().AsOrdered().Select(s => SeriesReport.Make(TrainingTests.Train(s, 50), s)!).ToArray();
        Assert.Null(reports[0].Reach);
        Assert.All(reports, r => Assert.InRange(r.TypicalError, 0.28, 0.42));
        Assert.True(reports[1].TypicalError < reports[1].LastTime / 2);
        var reach = reports[1].Reach!;
        Assert.Equal(1, reach.Sum(), 1e-3);
        Assert.True(reach.TakeLast(12).Sum() > 0.85, string.Join(" ", reach));
    }

    [Fact]
    public void OnlyForecastsHaveAMemory()
    {
        Assert.Equal(0, new ExperimentSpec { Memory = 8 }.Normalised().Memory);
        Assert.DoesNotContain("Memory", new ExperimentSpec().ToJson());
        var spec = Forecast with { Memory = 8 };
        Assert.Equal(8, ExperimentSpec.FromJson(spec.ToJson()).Memory);
        Assert.True(Forecast.NeedsRestart(spec));
        Assert.Equal(["Memory: off → 8"], spec.DifferencesFrom(Forecast));
        Assert.Contains(SweepKind.Memory, SweepSettings.Kinds(Forecast, false));
        Assert.DoesNotContain(SweepKind.Memory, SweepSettings.Kinds(new ExperimentSpec(), false));
        Assert.Equal([0, 4, 8, 16], SweepSettings.Values(SweepKind.Memory, Forecast, false).Select(v => v.Spec.Memory));
    }
}
