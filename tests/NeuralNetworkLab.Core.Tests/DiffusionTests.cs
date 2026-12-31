using NeuralNetworkLab.Activations;
using NeuralNetworkLab.Datasets;
using NeuralNetworkLab.Diffusion;
using NeuralNetworkLab.Initialisers;
using NeuralNetworkLab.Losses;
using NeuralNetworkLab.Networks;
using NeuralNetworkLab.Training;

namespace NeuralNetworkLab.Core.Tests;

/// <summary>Drawing digits out of noise.</summary>
public class DiffusionTests
{
    [Fact]
    public void NoiseTakesOverALittleAtATime()
    {
        var left = Enumerable.Range(0, Denoiser.Levels + 1).Select(Denoiser.Left).ToArray();
        Assert.Equal(1, left[0]);
        Assert.InRange(left[^1], 0, 0.001f);
        Assert.All(left.Zip(left.Skip(1)), l => Assert.True(l.Second < l.First));

        // however much noise there is, the pixels stay about the same size, which is easier on the network
        var random = new Random(1);
        var clean = Denoiser.Noise(random);
        foreach (var level in new[] { 0, 10, 25, 50 })
        {
            var size = Enumerable.Range(0, 200).Average(_ => Denoiser.Mix(clean, Denoiser.Noise(random), level).Average(v => v * v));
            Assert.InRange(size, 0.6, 1.5);
        }

        Assert.Equal(clean, Denoiser.Mix(clean, Denoiser.Noise(random), 0));
    }

    [Fact]
    public void ItLearnsToDrawWhatItIsAskedFor()
    {
        using var judge = new TrainingSession(new ExperimentSpec
        {
            HiddenLayers = [new LayerSpec(24, ActivationKind.ReLU)], OutputActivation = ActivationKind.Softmax, Loss = LossKind.CategoricalCrossEntropy, Initialiser = InitialiserKind.He, LearningRate = 0.002f, BatchSize = 32
        }, DigitsDataset.Load());
        for (var i = 0; i < 10; i++)
        {
            judge.StepEpoch();
        }

        using var session = new DiffusionTrainingSession(new DiffusionSpec());
        var reader = judge.Current.Network.Clone();
        double Right(int goes)
        {
            var artist = session.Current.Network.Clone();
            return Enumerable.Range(0, 100).Average(i => Dataset.Largest(reader.Forward(Denoiser.Draw(artist, i % 10, i, goes)[^1].Picture)) == i % 10 ? 1.0 : 0);
        }

        Assert.True(Right(50) < 0.4);
        Assert.Null(session.Save());
        session.Step(3000);
        Assert.True(Right(50) > 0.9, $"{Right(50):P0} of its drawings can be read");
        Assert.InRange(session.Current.Loss, 0.05, DiffusionTrainingSession.AverageLoss); // it does look at the picture

        // more goes, more variety
        var network = session.Current.Network.Clone();
        double Variety(int goes) => Enumerable.Range(0, 10).Average(digit =>
        {
            var drawings = Enumerable.Range(0, 10).Select(seed => Denoiser.Draw(network, digit, seed, goes)[^1].Picture).ToArray();
            return drawings.Skip(1).Average(d => Denoiser.Distance(d, drawings[0]));
        });
        Assert.True(Variety(10) > 1.2 * Variety(1), $"{Variety(10):0.00} against {Variety(1):0.00}");

        // and it carries on where it left off
        using var again = new DiffusionTrainingSession(new DiffusionSpec(), session.Save());
        Assert.Equal((session.Current.Steps, session.Current.History.Count), (again.Current.Steps, again.Current.History.Count));
        Assert.Equal(Denoiser.Draw(network, 4, 9)[^1].Picture, Denoiser.Draw(again.Current.Network.Clone(), 4, 9)[^1].Picture);
        again.Step(200);
        Assert.InRange(again.Current.Loss, 0, session.Current.Loss * 1.15);
        Assert.Throws<InvalidDataException>(() => new DiffusionTrainingSession(new DiffusionSpec(Neurons: 32), session.Save()));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(7)]
    [InlineData(50)]
    public void ADrawingGoesFromNoiseToItsLastGuess(int goes)
    {
        var network = Denoiser.Create(16, 1);
        var steps = Denoiser.Draw(network, 3, seed: 5, goes);
        Assert.Equal((goes + 1, Denoiser.Levels, 0), (steps.Count, steps[0].Level, steps[^1].Level));
        Assert.Null(steps[0].Guess);
        Assert.All(steps[^1].Picture.Zip(steps[^1].Guess!), p => Assert.Equal(p.First, p.Second, 1e-4f));
        Assert.Equal(steps[^1].Picture, Denoiser.Draw(network, 3, seed: 5, goes)[^1].Picture);
    }

    [Fact]
    public void TheClosestToARealDigitIsItself()
    {
        var real = DigitsDataset.Load().Train[42];
        Assert.Same(real, Denoiser.Closest(real.Inputs));
    }
}
