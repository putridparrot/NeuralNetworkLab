using System.Reflection;
using System.Text.Json;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using NeuralNetworkLab.Activations;
using NeuralNetworkLab.Datasets;
using NeuralNetworkLab.Export;
using NeuralNetworkLab.Networks;
using NeuralNetworkLab.Training;

namespace NeuralNetworkLab.Core.Tests;

public class ExportTests
{
    internal static MethodInfo Compile(string code)
    {
        var references = ((string)AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES")!).Split(Path.PathSeparator)
            .Where(p => Path.GetFileName(p) is "System.Private.CoreLib.dll" or "System.Runtime.dll").Select(p => MetadataReference.CreateFromFile(p));
        var compilation = CSharpCompilation.Create("Exported" + Guid.NewGuid().ToString("N"), [CSharpSyntaxTree.ParseText(code)], references, new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var stream = new MemoryStream();
        var result = compilation.Emit(stream);
        Assert.True(result.Success, string.Join("\n", result.Diagnostics) + "\n" + code);
        return Assembly.Load(stream.ToArray()).GetTypes().Single(t => t.IsPublic).GetMethod("Predict")!;
    }

    private static void Same(ExperimentSpec spec)
    {
        var data = DatasetBuilder.Build(spec);
        using var session = new TrainingSession(spec, data);
        for (var i = 0; i < 20; i++)
        {
            session.StepEpoch();
        }

        var network = session.Current.Network.Clone();
        var predict = Compile(NetworkExport.CSharp("My network", spec, data, network, 20));
        var asks = NetworkUse.Asks(spec);
        var random = new Random(1);
        for (var i = 0; i < 10; i++)
        {
            var values = asks.Select(_ => 3 * random.NextSingle() - 1.5f).ToArray();
            var expected = network.Forward(NetworkUse.Inputs(spec, values)).ToArray();
            if (spec.SeriesProblem is { } series)
            {
                expected[0] = series.Decode(expected[0], values); // the code answers in the series' own units
            }

            var answer = predict.Invoke(null, values.Cast<object>().ToArray());
            var actual = answer as float[] ?? [(float)answer!];
            Assert.Equal(expected.Length, actual.Length);
            Assert.All(expected.Zip(actual), p => Assert.Equal(p.First, p.Second, 1e-4f * (1 + MathF.Abs(p.First))));
        }
    }

    [Fact]
    public void TheCodeGivesTheNetworksAnswersForEveryProblem()
    {
        foreach (var problem in Enum.GetValues<ProblemKind>())
        {
            var spec = new ExperimentSpec { Classes = 3 }.WithProblem(problem);
            foreach (var output in spec.AvailableOutputs)
            {
                Same((spec with { OutputActivation = output }).Normalised());
                Same((spec with { OutputActivation = output, HiddenLayers = [] }).Normalised());
            }
        }
    }

    [Fact]
    public void TheCodeGivesTheNetworksAnswersForEveryActivationAndInput()
    {
        foreach (var activation in Activation.Hidden)
        {
            Same(new ExperimentSpec { Features = InputFeatures.ForPlane, HiddenLayers = [new LayerSpec(5, activation), new LayerSpec(3, activation)] });
        }

        foreach (var feature in InputFeatures.ForPlane)
        {
            Same(new ExperimentSpec { Features = [feature], HiddenLayers = [] });
        }
    }

    [Fact]
    public void TheCodeSkipsAsTheNetworkDoes()
    {
        var spec = new ExperimentSpec { Skips = true, HiddenLayers = [.. new[] { 5, 5, 5, 3 }.Select(n => new LayerSpec(n, ActivationKind.Sigmoid))] };
        Same(spec);
        Assert.DoesNotContain("Add(", NetworkExport.CSharp("None", spec with { Skips = false }, DatasetBuilder.Build(spec), (spec with { Skips = false }).CreateNetwork(), 0));
        using var json = JsonDocument.Parse(NetworkExport.Json(spec, DatasetBuilder.Build(spec), spec.CreateNetwork(), 0));
        Assert.Equal([false, true, true, false, false], json.RootElement.GetProperty("layers").EnumerateArray().Select(l => l.TryGetProperty("thenAddInputs", out _)));
    }

    [Fact]
    public void TheCodeRemembersAsTheNetworkDoes()
    {
        var spec = new ExperimentSpec { Memory = 4 }.WithProblem(ProblemKind.Forecast);
        Same(spec);
        Same((spec with { HiddenLayers = [] }).Normalised());
        var bikes = (spec with { Series = SeriesData.Bikes with { Others = [new("temp", false)] } }).Normalised(); // an input that isn't read in order
        Assert.Equal((4, 1), (bikes.Memory, bikes.CreateNetwork().Memory!.Others));
        Same(bikes);
        using var json = JsonDocument.Parse(NetworkExport.Json(bikes, DatasetBuilder.Build(bikes), bikes.CreateNetwork(), 0));
        Assert.Equal(7, json.RootElement.GetProperty("memory").GetProperty("steps").GetInt32());
    }

    [Fact]
    public void AStraightLineIsLearntAsItsRule()
    {
        var spec = new ExperimentSpec { HiddenLayers = [] }.WithProblem(ProblemKind.NoisyLine);
        var data = DatasetBuilder.Build(spec);
        using var session = new TrainingSession(spec, data);
        for (var i = 0; i < 200; i++)
        {
            session.StepEpoch();
        }

        var predict = Compile(NetworkExport.CSharp("Line", spec, data, session.Current.Network, 200));
        Assert.Equal(0.45f, (float)predict.Invoke(null, [0.5f])!, 0.03f); // 0.7 x 0.5 + 0.1
    }

    [Fact]
    public void OddNamesStayNames()
    {
        var table = new TableData(["class", "in", "In!", "9 lives\n} evil();"], ["a: </summary>\nevil();"], [[0, 0, 0, 0, 1], [1, 1, 1, 1, 0]]);
        var spec = (new ExperimentSpec { Table = table }.WithProblem(ProblemKind.Table) with { Table = table }).Normalised();
        Same(spec);
        Assert.Equal("Network", NetworkExport.ClassName("!?"));
        Assert.Equal("Network1BitAdder", NetworkExport.ClassName("1-bit adder"));
    }

    [Fact]
    public void JsonHoldsEveryWeight()
    {
        var spec = new ExperimentSpec();
        var network = spec.CreateNetwork();
        using var json = JsonDocument.Parse(NetworkExport.Json(spec, DatasetBuilder.Build(spec), network, 0));
        var layers = json.RootElement.GetProperty("layers").EnumerateArray().ToArray();
        Assert.Equal(network.Layers.Count, layers.Length);
        Assert.Equal(network.Layers[1].Weights[2, 5], layers[1].GetProperty("weights")[2][5].GetSingle());

        network.Layers[0].Weights.Values[0] = float.NaN;
        Assert.False(NetworkExport.IsPossible(network));
    }
}
