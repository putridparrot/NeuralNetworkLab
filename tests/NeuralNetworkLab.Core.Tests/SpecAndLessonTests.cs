using System.Text.Json;
using NeuralNetworkLab.Activations;
using NeuralNetworkLab.Concepts;
using NeuralNetworkLab.Datasets;
using NeuralNetworkLab.Lessons;
using NeuralNetworkLab.Losses;
using NeuralNetworkLab.Networks;
using NeuralNetworkLab.Training;

namespace NeuralNetworkLab.Core.Tests;

public class SpecAndLessonTests
{
    [Fact]
    public void AnotherKindOfProblemGetsItsUsualInputsAndOutput()
    {
        var curve = new ExperimentSpec().WithProblem(ProblemKind.Sine);
        Assert.Equal([InputFeature.X1], curve.Features);
        Assert.Equal(ActivationKind.Linear, curve.OutputActivation);

        var gate = curve.WithProblem(ProblemKind.GateXor);
        Assert.Equal([InputFeature.X1, InputFeature.X2], gate.Features);
        Assert.Equal((ActivationKind.Sigmoid, LossKind.BinaryCrossEntropy), (gate.OutputActivation, gate.Loss));

        // NOT has one input, and the gates after it get their second one back
        var not = gate.WithProblem(ProblemKind.GateNot);
        Assert.Equal([InputFeature.X1], not.Features);
        Assert.Equal([InputFeature.X1, InputFeature.X2], not.WithProblem(ProblemKind.GateAnd).Features);

        // the same kind: your choices stay
        var chosen = new ExperimentSpec { Features = [InputFeature.X1TimesX2] }.WithProblem(ProblemKind.Xor);
        Assert.Equal([InputFeature.X1TimesX2], chosen.Features);
    }

    [Fact]
    public void DefaultsAreWhatEachProblemStartsWith()
    {
        var table = TableData.Default.WithInputs(4);
        foreach (var problem in Enum.GetValues<ProblemKind>())
        {
            var changed = (new ExperimentSpec { Table = table }.WithProblem(problem) with { HiddenLayers = [], LearningRate = 1, Dropout = 0.5f, Seed = 9 }).Normalised();
            Assert.True(changed.Defaults().IsSameAs(new ExperimentSpec { Table = table }.WithProblem(problem)), $"{problem}");
        }

        var bikes = new ExperimentSpec { Series = SeriesData.Bikes }.WithProblem(ProblemKind.Forecast);
        Assert.Equal(SeriesData.Bikes.Name, (bikes with { Memory = 8 }).Defaults().SeriesOrExample.Name); // the data stays
    }

    [Fact]
    public void RoundTripsThroughJson()
    {
        var spec = new ExperimentSpec
        {
            Problem = ProblemKind.Spirals, Classes = 3, Features = [InputFeature.X1, InputFeature.SinX2], Dropout = 0.1f,
            HiddenLayers = [new LayerSpec(7, ActivationKind.Gelu)], Table = TableData.Default.WithInputs(2)
        }.Normalised();
        Assert.Equal(spec.ToJson(), ExperimentSpec.FromJson(spec.ToJson()).ToJson());
    }

    [Theory]
    [InlineData("")]
    [InlineData("nonsense")]
    [InlineData("null")]
    [InlineData("""{ "Problem": "Tides" }""")]
    public void RejectsFilesThatArentExperiments(string json) => Assert.ThrowsAny<JsonException>(() => ExperimentSpec.FromJson(json));

    [Fact]
    public void RepairsMissingOrWildValues()
    {
        var spec = ExperimentSpec.FromJson("""{ "HiddenLayers": null, "Features": null, "Table": null, "BatchSize": -4, "SampleCount": 99999999, "Noise": 50 }""");
        using var session = new TrainingSession(spec);
        Assert.Equal(1, spec.BatchSize);
        Assert.Equal(2000, spec.SampleCount);
    }

    /// <summary>Any problem with any output, loss and inputs must give something that can train.</summary>
    [Fact]
    public void EveryCombinationRuns()
    {
        foreach (var problem in Enum.GetValues<ProblemKind>())
        {
            foreach (var output in Enum.GetValues<ActivationKind>())
            {
                foreach (var loss in Enum.GetValues<LossKind>())
                {
                    foreach (var classes in new[] { 2, 4 })
                    {
                        var spec = new ExperimentSpec { Problem = problem, OutputActivation = output, Loss = loss, Classes = classes, SampleCount = 20, Features = [InputFeature.X2] }.Normalised();
                        using var session = new TrainingSession(spec);
                        session.StepEpoch();
                        Assert.False(session.Current.Diverged);
                        Assert.Equal(spec.OutputCount, session.Data.OutputNames.Count);
                        Assert.Equal(spec.InputCount, session.Data.InputNames.Count);
                    }
                }
            }
        }
    }

    [Fact]
    public void OnlyStructuralChangesNeedARestart()
    {
        var spec = new ExperimentSpec();
        Assert.False(spec.NeedsRestart(spec with { LearningRate = 1, BatchSize = 3, L2 = 0.1f, Dropout = 0.5f }));
        Assert.True(spec.NeedsRestart(spec with { HiddenLayers = [] }));
        Assert.True(spec.NeedsRestart(spec with { Noise = 0.2f }));
        Assert.False(spec.NeedsRestart(spec with { HiddenLayers = [.. spec.HiddenLayers] }));
    }

    [Fact]
    public void SkipsNeedTwoLayersTheSameSize()
    {
        var spec = new ExperimentSpec { Skips = true, HiddenLayers = [new LayerSpec(5, ActivationKind.Tanh), new LayerSpec(5, ActivationKind.ReLU)] };
        Assert.True(spec.CanSkip);
        Assert.True(spec.NeedsRestart(spec with { Skips = false }));
        Assert.Equal(["Skip connections: off → on"], spec.DifferencesFrom(spec with { Skips = false }));
        Assert.True(ExperimentSpec.FromJson(spec.ToJson()).Skips);
        Assert.DoesNotContain("Skips", (spec with { Skips = false }).ToJson());

        var uneven = spec with { HiddenLayers = [new LayerSpec(5, ActivationKind.Tanh), new LayerSpec(4, ActivationKind.Tanh)] };
        Assert.False(uneven.CanSkip);
        Assert.DoesNotContain(uneven.CreateNetwork().Layers, l => l.Skips);
        Assert.DoesNotContain(new ExperimentSpec { Skips = true, HiddenLayers = [new LayerSpec(2, ActivationKind.Tanh)] }.CreateNetwork().Layers, l => l.Skips); // not past the only layer
    }

    [Fact]
    public void DescribesDifferences() =>
        Assert.Equal(["Learning rate: 0.01 → 0.1"], (new ExperimentSpec { LearningRate = 0.1f }).DifferencesFrom(new ExperimentSpec()));

    [Fact]
    public void TablesResize()
    {
        var table = TableData.Default.WithInputs(4).WithOutputs(1).WithRow();
        Assert.True(table.IsValid);
        Assert.Equal(5, table.ColumnCount);
        Assert.Equal([0, 0, 1, 0, 1], table.Rows[1]);
    }

    [Fact]
    public void EveryLessonLoadsAndCanBeFinished()
    {
        foreach (var lesson in LessonLibrary.All)
        {
            Assert.InRange(lesson.Idea.Length, 100, 400); // enough for someone new to it, but not a wall of text
            Assert.All(lesson.Concepts, id => Assert.NotNull(ConceptLibrary.Get(id)));
            foreach (var step in lesson.Steps.Where(s => s.Setup is not null))
            {
                Assert.Equal(step.Setup!.Normalised().ToJson(), step.Setup.ToJson());
                Assert.NotNull(step.Done);
                using var session = new TrainingSession(step.Setup);
                Assert.False(step.Done(session.Current, step.Setup), $"{lesson.Id}: already done before starting: {step.Task}");
                for (var i = 0; i < 600 && !step.Done(session.Current, step.Setup); i++)
                {
                    session.StepEpoch();
                }

                Assert.True(step.Done(session.Current, step.Setup), $"{lesson.Id}: never done: {step.Task} ({session.Current.TrainAccuracy})");
            }
        }
    }

    [Fact]
    public void LessonsShowWhatTheySay()
    {
        static TrainingSnapshot Run(string lesson, int step, int epochs) => TrainingTests.Train(LessonLibrary.Find(lesson)!.Steps[step].Setup!, epochs);

        // along x₂ = 0, as the lesson says: orange, blue, then orange, even if it's paused as soon as the step is done
        var step = LessonLibrary.Find("picture")!.Steps[0];
        using var circle = new TrainingSession(step.Setup!);
        while (!step.Done!(circle.Current, step.Setup!))
        {
            circle.StepEpoch();
        }

        foreach (var network in new[] { circle.Current.Network.Clone(), Run("picture", 0, 200).Network.Clone() })
        {
            var along = new[] { -0.8f, 0, 0.8f }.Select(x => network.Forward([x, 0])[0]).ToArray();
            Assert.True(along is [< 0.3f, > 0.7f, < 0.3f], string.Join(", ", along));
        }

        Assert.True(Run("xor", 0, 100).TrainAccuracy < 0.75);
        Assert.True(Run("activation", 0, 100).TrainAccuracy < 0.75);
        Assert.True(Run("initialisation", 0, 50).TrainAccuracy < 0.75);
        Assert.True(Run("vanishing", 0, 100).TrainAccuracy < 0.75);

        // too many layers, then the same ones with the box ticked: whatever the seed, as it says to press Run again
        var (few, many) = (LessonLibrary.Find("skips")!.Steps[0].Setup!, LessonLibrary.Find("skips")!.Steps[1].Setup!);
        Assert.True(TrainingTests.Train(few, 100).TrainAccuracy >= 0.95);
        foreach (var seed in new[] { 1, 2, 3 })
        {
            var stuck = TrainingTests.Train(many with { Seed = seed }, 100);
            Assert.True(stuck.TrainAccuracy < 0.8);
            Assert.True(stuck.Layers[0].GradientSize * (seed == many.Seed ? 10_000 : 100) < stuck.Layers[^1].GradientSize); // how much it fades varies a lot
            var skipping = many with { Seed = seed, Skips = true };
            Assert.True(LessonLibrary.Find("skips")!.Steps[2].Done!(TrainingTests.Train(skipping, 100), skipping));
        }

        Assert.True(Run("learning-rate", 1, 50).TrainLoss < 0.7 * Run("learning-rate", 0, 50).TrainLoss);
        Assert.True(Run("learning-rate", 2, 30).TrainLoss > Run("learning-rate", 1, 50).TrainLoss);
        Assert.True(Run("optimisers", 1, 100).TrainLoss < Run("optimisers", 0, 100).TrainLoss);
        Assert.True(Run("shape", 1, 300).TrainLoss < Run("shape", 0, 300).TrainLoss);
        Assert.True(Run("shape", 2, 300).TrainLoss < Run("shape", 1, 300).TrainLoss);
        var memorised = Run("overfitting", 0, 400);
        Assert.True(memorised.TestLoss > 1.5 * memorised.TrainLoss);
        Assert.True(Run("overfitting", 1, 400).TestLoss < memorised.TestLoss);
        Assert.True(Run("overfitting", 2, 100).TestLoss < memorised.TestLoss);
    }
}
