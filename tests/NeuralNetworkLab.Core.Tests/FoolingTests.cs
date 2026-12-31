using NeuralNetworkLab.Activations;
using NeuralNetworkLab.Datasets;
using NeuralNetworkLab.Initialisers;
using NeuralNetworkLab.Losses;
using NeuralNetworkLab.Networks;
using NeuralNetworkLab.Training;

namespace NeuralNetworkLab.Core.Tests;

public class FoolingTests
{
    private static TrainingSnapshot Trained(int filters) => TrainingTests.Train(new ExperimentSpec
    {
        HiddenLayers = [new LayerSpec(24, ActivationKind.ReLU)], OutputActivation = ActivationKind.Softmax, Loss = LossKind.CategoricalCrossEntropy,
        Initialiser = InitialiserKind.He, LearningRate = 0.002f, BatchSize = 32, L2 = 0.001f, Filters = filters
    }, 10, DigitsDataset.Load());

    [Theory]
    [InlineData(0)]
    [InlineData(3)]
    public void InputGradientsAreRight(int filters)
    {
        const float nudge = 2e-3f;
        var random = new Random(4);
        var picture = Enumerable.Range(0, 36).Select(_ => random.NextSingle() - 0.5f).ToArray();
        var network = DenseNetwork.Create(36, [new LayerSpec(5, ActivationKind.Tanh)], 3, ActivationKind.Softmax, InitialiserKind.He, 7, filters);
        float Gap()
        {
            network.Forward(picture);
            return network.Output.Sums[1] - network.Output.Sums[2];
        }

        Gap();
        var slopes = network.InputGradients([0, 1, -1]);
        Assert.All(network.Parameters, p => Assert.All(p.Gradients, g => Assert.Equal(0, g)));
        for (var i = 0; i < picture.Length; i++)
        {
            var was = picture[i];
            picture[i] = was + nudge;
            var up = Gap();
            picture[i] = was - nudge;
            var down = Gap();
            picture[i] = was;
            Assert.Equal((up - down) / (2 * nudge), slopes[i], 0.02f);
        }
    }

    [Theory]
    [InlineData(0)]
    [InlineData(8)]
    public void ASmallChangeFoolsItAndARandomOneDoesNot(int filters)
    {
        var network = Trained(filters).Network.Clone();
        var weights = network.Parameters.SelectMany(p => p.Values).ToArray();
        var seven = DigitsDataset.Load().Test[7].Inputs;
        Assert.Equal(7, Dataset.Largest(network.Forward(seven)));
        Assert.Null(Fooling.Find(network, seven, 7)); // it says that already

        var three = Fooling.Find(network, seven, 3)!;
        Assert.Equal((7, 3), (three.From, three.To));
        Assert.Equal(3, Dataset.Largest(network.Forward(Fooling.Apply(seven, three.Change))));
        Assert.Equal(7, Dataset.Largest(network.Forward(Fooling.Apply(seven, three.Change, 0.95f)))); // so it's no more than it takes
        Assert.All(Fooling.Apply(seven, three.Change, 3), p => Assert.InRange(p, 0, 1));
        Assert.True(Fooling.Easiest(network, seven)!.Size <= three.Size);
        Assert.Equal(weights, network.Parameters.SelectMany(p => p.Values));

        var survey = Fooling.Survey(network, DigitsDataset.Load().Test.Take(100));
        Assert.InRange(survey.Pictures, 85, 100);
        Assert.True(survey.Fooled > 0.95 * survey.Pictures, $"{survey}");
        Assert.True(survey.FooledByChance < 0.05 * survey.Pictures, $"{survey}");
        Assert.InRange(survey.PixelChange, 0.01, 0.08);
    }

    [Fact]
    public void ARandomChangeIsTheSizeItShouldBe()
    {
        var picture = DigitsDataset.Load().Test[0].Inputs;
        var changed = Fooling.ApplyRandom(picture, 1.3f, new Random(3));
        Assert.Equal(1.3f, new PictureChange(0, 1, changed.Zip(picture, (a, b) => a - b).ToArray()).Size, 0.01f);
        Assert.Equal(picture, Fooling.ApplyRandom(picture, 0, new Random(3)), (a, b) => MathF.Abs(a - b) < 0.001f);
    }

    [Fact]
    public void ANetworkWithNothingToGoByIsLeftAlone()
    {
        var network = DenseNetwork.Create(64, [], 10, ActivationKind.Softmax, InitialiserKind.Zeros, 1);
        network.Layers[0].Biases.Values[4] = 1; // always says 4
        Assert.Null(Fooling.Easiest(network, DigitsDataset.Load().Test[0].Inputs));
        Assert.Equal(0, Fooling.Survey(network, DigitsDataset.Load().Test.Take(50)).Fooled);
    }
}
