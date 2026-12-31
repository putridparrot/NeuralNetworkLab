using NeuralNetworkLab.Activations;
using NeuralNetworkLab.Datasets;
using NeuralNetworkLab.Initialisers;
using NeuralNetworkLab.Losses;
using NeuralNetworkLab.Networks;
using NeuralNetworkLab.Training;

namespace NeuralNetworkLab.Core.Tests;

public class FilterTests
{
    private static readonly ExperimentSpec Digits = new()
    {
        HiddenLayers = [new LayerSpec(24, ActivationKind.ReLU)], OutputActivation = ActivationKind.Softmax, Loss = LossKind.CategoricalCrossEntropy,
        Initialiser = InitialiserKind.He, LearningRate = 0.002f, BatchSize = 32, L2 = 0.001f
    };

    [Fact]
    public void AFilterFindsItsPatternWhereverItIs()
    {
        var filters = Upright();
        var picture = new float[36];
        for (var y = 1; y < 4; y++)
        {
            picture[y * 6 + 4] = 1; // three pixels down, in the fifth column
        }

        filters.Forward(picture);
        Assert.Equal(3, filters.Maps[2 * 6 + 4]); // the middle of the stroke
        Assert.Equal(2, filters.Maps[1 * 6 + 4]); // its end
        Assert.Equal(0, filters.Maps[2 * 6 + 3]); // beside it the sum is negative, and ReLU makes that 0
        Assert.Equal([0, 0, 2, 0, 0, 3, 0, 0, 1], filters.Outputs);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(4)]
    public void PushesAndTheBiasAddUpToTheSum(int filters)
    {
        var network = DenseNetwork.Create(64, [new LayerSpec(24, ActivationKind.ReLU)], 10, ActivationKind.Softmax, InitialiserKind.He, 1, filters);
        network.Output.Biases.Values.AsSpan().Fill(0.5f);
        network.Forward(DigitsDataset.Load().Test[0].Inputs);
        foreach (var layer in network.Layers)
        {
            for (var n = 0; n < layer.NeuronCount; n++)
            {
                Assert.Equal(layer.Sums[n], layer.PushesOn(n).Sum() + layer.Biases.Values[n], 4);
            }
        }
    }

    [Fact]
    public void PastTheEdgeCountsAsNothing()
    {
        var filters = Upright();
        filters.Weights.Values[3] = filters.Weights.Values[5] = 0; // so each side comes to 2
        filters.Forward(Enumerable.Repeat(1f, 36).ToArray());
        Assert.Equal(1, filters.Maps[1 * 6]); // on the left edge only one side has anything in it: 3 - 2
        Assert.Equal(0, filters.Maps[1 * 6 + 1]); // both sides: 3 - 4
    }

    [Fact]
    public void ACopyDoesntChange()
    {
        var network = DenseNetwork.Create(64, [], 10, ActivationKind.Softmax, InitialiserKind.He, 1, 4);
        Assert.Equal((64, 4 * 10 + (4 * 16 + 1) * 10), (network.InputCount, network.ParameterCount));
        var copy = network.Clone();
        var picture = DigitsDataset.Load().Test[0].Inputs;
        var before = network.Forward(picture).ToArray();
        network.Filters!.Weights.Values[0] += 1;
        Assert.Equal(before, copy.Forward(picture));
    }

    [Fact]
    public void FiltersReadDigitsBetterEspeciallyWhenTheyMove()
    {
        // what the lesson, the guide and the page say; done side by side as each takes a few seconds
        var ends = new[] { 0, 16 }.AsParallel().AsOrdered().WithDegreeOfParallelism(2)
            .Select(f => TrainingTests.Train(Digits with { Filters = f }, 20, DigitsDataset.Load())).ToArray();
        var moved = ends.Select(e => DigitsDataset.RightWhenMoved(e.Network)).ToArray();
        Assert.True(ends[1].TestAccuracy > ends[0].TestAccuracy + 0.005, $"{ends[0].TestAccuracy} and {ends[1].TestAccuracy}");
        Assert.InRange(moved[0], 0.4, 0.58); // "about half"
        Assert.InRange(moved[1], 0.6, 0.75); // "about two thirds"
    }

    [Fact]
    public void OnlyPicturesHaveFilters()
    {
        Assert.Equal(0, (Digits with { Filters = 8 }).Normalised().Filters); // the Lab's problems aren't pictures
        Assert.DoesNotContain("Filters", new ExperimentSpec().ToJson());
        Assert.True(Digits.NeedsRestart(Digits with { Filters = 8 }));
        Assert.Contains(SweepKind.Filters, SweepSettings.Kinds(Digits, true));
        Assert.DoesNotContain(SweepKind.Filters, SweepSettings.Kinds(new ExperimentSpec(), false));
        Assert.Equal([0, 4, 8, 16], SweepSettings.Values(SweepKind.Filters, Digits, true).Select(v => v.Spec.Filters));
    }

    /// <summary>One filter for a 6x6 picture that likes an upright line with nothing to either side.</summary>
    private static Convolution Upright()
    {
        var filters = new Convolution(6, 1);
        float[] weights = [-1, 1, -1, -1, 1, -1, -1, 1, -1];
        weights.CopyTo(filters.Weights.Values, 0);
        return filters;
    }
}
