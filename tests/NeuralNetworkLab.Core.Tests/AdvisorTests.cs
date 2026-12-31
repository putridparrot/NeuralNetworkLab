using NeuralNetworkLab.Activations;
using NeuralNetworkLab.Concepts;
using NeuralNetworkLab.Datasets;
using NeuralNetworkLab.Initialisers;
using NeuralNetworkLab.Lessons;
using NeuralNetworkLab.Networks;
using NeuralNetworkLab.Optimisers;
using NeuralNetworkLab.Training;

namespace NeuralNetworkLab.Core.Tests;

public class AdvisorTests
{
    private static IReadOnlyList<Advice> Review(ExperimentSpec spec, int epochs)
    {
        spec = spec.Normalised();
        return TrainingAdvisor.Review(TrainingTests.Train(spec, epochs), spec);
    }

    private static LayerSpec[] Layers(ActivationKind activation, int neurons, int count) => Enumerable.Repeat(new LayerSpec(neurons, activation), count).ToArray();

    [Fact]
    public void NoticesARunThatBlewUp() =>
        Assert.Equal("Training blew up", Assert.Single(Review(new ExperimentSpec
        {
            Problem = ProblemKind.Sine, HiddenLayers = Layers(ActivationKind.ReLU, 8, 3), Optimiser = OptimiserKind.Sgd, LearningRate = 5
        }, 30)).Title);

    [Fact]
    public void NoticesZeroWeights() =>
        Assert.Contains(Review(new ExperimentSpec { Initialiser = InitialiserKind.Zeros }, 5), a => a.Concept == "initialisation");

    [Fact]
    public void NoticesLinearLayers() =>
        Assert.Contains(Review(new ExperimentSpec { HiddenLayers = Layers(ActivationKind.Linear, 4, 2) }, 5), a => a.Concept == "activation");

    [Fact]
    public void NoticesVanishingGradients() =>
        Assert.Contains(Review(new ExperimentSpec { HiddenLayers = Layers(ActivationKind.Sigmoid, 6, 5), Optimiser = OptimiserKind.Sgd, LearningRate = 0.1f }, 50), a => a.Concept == "vanishing-gradients");

    [Fact]
    public void NoticesDeadNeurons()
    {
        var spec = new ExperimentSpec { HiddenLayers = Layers(ActivationKind.ReLU, 2, 1) };
        using var session = new TrainingSession(spec);
        session.SetWeight(0, 0, null, -50);
        Assert.Contains(TrainingAdvisor.Review(session.Current, spec), a => a.Concept == "dead-relu");
    }

    [Fact]
    public void NoticesOverfitting()
    {
        var setup = LessonLibrary.Find("overfitting")!.Steps[0].Setup!;
        Assert.Contains(Review(setup, 400), a => a.Concept == "overfitting");
    }

    [Fact]
    public void SaysWhenItsSolved() => Assert.Contains(Review(new ExperimentSpec { LearningRate = 0.02f }, 300), a => a.Level == AdviceLevel.Good);

    [Fact]
    public void AStraightLineIsNotToldToBend()
    {
        var line = Titles(new ExperimentSpec { Problem = ProblemKind.NoisyLine, HiddenLayers = [], Noise = 0.3f, LearningRate = 0.02f });
        Assert.DoesNotContain("Stuck: no hidden layer", line);
        Assert.Contains("As good as it gets", line);

        var blobs = Titles(new ExperimentSpec { Problem = ProblemKind.Blobs, HiddenLayers = [], Noise = 0.5f, LearningRate = 0.02f });
        Assert.DoesNotContain("Stuck: no hidden layer", blobs);
        Assert.Contains("Levelled off", blobs);
    }

    [Fact]
    public void ACurveIsStillToldToBend() =>
        Assert.Contains("Stuck: no hidden layer", Titles(new ExperimentSpec { Problem = ProblemKind.Sine, HiddenLayers = [], LearningRate = 0.02f }));

    /// <summary>Everything it says during a run. The loss wobbles, so what it says at any one epoch is down to luck.</summary>
    private static string[] Titles(ExperimentSpec spec)
    {
        spec = spec.Normalised();
        using var session = new TrainingSession(spec);
        return Enumerable.Range(0, 400).SelectMany(_ =>
        {
            session.StepEpoch();
            return TrainingAdvisor.Review(session.Current, spec).Select(a => a.Title);
        }).Distinct().ToArray();
    }

    [Fact]
    public void EveryAdviceConceptExists()
    {
        string[] used = ["learning-rate", "initialisation", "activation", "dead-relu", "vanishing-gradients", "overfitting", "loss", "training", "hidden-layer", "noise"];
        Assert.All(used, id => Assert.NotNull(ConceptLibrary.Get(id)));
    }
}
