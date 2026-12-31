using System.Text.Json;
using NeuralNetworkLab.Activations;
using NeuralNetworkLab.Datasets;
using NeuralNetworkLab.Games;
using NeuralNetworkLab.Language;
using NeuralNetworkLab.Losses;
using NeuralNetworkLab.Networks;
using NeuralNetworkLab.Optimisers;
using NeuralNetworkLab.Training;

namespace NeuralNetworkLab.Core.Tests;

/// <summary>Carrying on from what was learnt another time.</summary>
public class SavedRunTests
{
    private static T ThroughAFile<T>(T saved) => JsonSerializer.Deserialize<T>(JsonSerializer.Serialize(saved))!;

    private static float[] Weights(DenseNetwork network) => network.Parameters.SelectMany(p => p.Values).ToArray();

    [Theory]
    [InlineData(OptimiserKind.Sgd, ProblemKind.Circles, 0)]
    [InlineData(OptimiserKind.Momentum, ProblemKind.Circles, 0)]
    [InlineData(OptimiserKind.RmsProp, ProblemKind.Circles, 0)]
    [InlineData(OptimiserKind.Adam, ProblemKind.Circles, 0)]
    [InlineData(OptimiserKind.Adam, ProblemKind.Forecast, 4)]
    public void CarriesOnFromWhereItWas(OptimiserKind optimiser, ProblemKind problem, int memory)
    {
        var spec = new ExperimentSpec { Optimiser = optimiser, LearningRate = 0.01f, Memory = memory }.WithProblem(problem) with { Memory = memory, Optimiser = optimiser };
        CarriesOn(spec, null, 20);
    }

    [Fact]
    public void CarriesOnWithFiltersAndPictures()
    {
        CarriesOn(new ExperimentSpec { Filters = 4, HiddenLayers = [new LayerSpec(8, ActivationKind.ReLU)], OutputActivation = ActivationKind.Softmax, Loss = LossKind.CategoricalCrossEntropy, LearningRate = 0.002f }, DigitsDataset.Load(), 2);
        CarriesOn(Autoencoder.Spec(), Autoencoder.Data, 2);
    }

    private static void CarriesOn(ExperimentSpec spec, Dataset? data, int epochs)
    {
        using var first = new TrainingSession(spec, data);
        Assert.Null(first.Save()); // nothing learnt yet
        for (var i = 0; i < epochs; i++)
        {
            first.StepEpoch();
        }

        using var second = new TrainingSession(spec, data, from: ThroughAFile(first.Save()!));
        var (was, now) = (first.Current, second.Current);
        Assert.Equal(Weights(was.Network), Weights(now.Network));
        Assert.Equal((was.Epoch, was.Steps, was.TrainLoss, was.TestLoss), (now.Epoch, now.Steps, now.TrainLoss, now.TestLoss));
        Assert.Equal(was.History, now.History);

        second.StepEpoch();
        Assert.Equal(was.Epoch + 1, second.Current.Epoch);
        Assert.Equal(was.History.Count + 1, second.Current.History.Count);
        Assert.InRange(second.Current.TrainLoss, 0, was.TrainLoss * 1.25 + 0.01); // no jump: the optimiser remembers too
    }

    [Fact]
    public void TheOptimiserCarriesOnExactly()
    {
        // with everything in one batch, the order it learns in makes no difference to speak of
        var spec = new ExperimentSpec { Optimiser = OptimiserKind.Adam, BatchSize = 100000 };
        using var first = new TrainingSession(spec);
        for (var i = 0; i < 10; i++)
        {
            first.StepEpoch();
        }

        using var second = new TrainingSession(spec, from: ThroughAFile(first.Save()!));
        first.StepEpoch();
        second.StepEpoch();
        Assert.All(Weights(first.Current.Network).Zip(Weights(second.Current.Network)), w => Assert.Equal(w.First, w.Second, 1e-4f));
    }

    [Fact]
    public void WhatDoesNotFitIsRefused()
    {
        var spec = new ExperimentSpec();
        using var session = new TrainingSession(spec);
        session.StepEpoch();
        var run = session.Save()!;
        Assert.Throws<InvalidDataException>(() => new TrainingSession(spec with { HiddenLayers = [new LayerSpec(3, ActivationKind.Tanh)] }, from: run));
        Assert.Throws<InvalidDataException>(() => new TrainingSession(spec, from: run with { Weights = [.. run.Weights.Skip(1)] }));
        Assert.Throws<InvalidDataException>(() => new TrainingSession(spec, from: run with { Weights = null! }));
        var broken = run.Weights.Select(w => w.ToArray()).ToArray();
        BitConverter.GetBytes(float.NaN).CopyTo(broken[0], 0);
        Assert.Throws<InvalidDataException>(() => new TrainingSession(spec, from: run with { Weights = broken }));
    }

    [Fact]
    public void TheGameCarriesOn()
    {
        using var first = new GameTrainingSession(new GameSpec());
        Assert.Null(first.Save());
        for (var i = 0; i < 1000; i++)
        {
            first.StepGame();
        }

        using var second = new GameTrainingSession(new GameSpec(), ThroughAFile(first.Save()!));
        Assert.Equal(Weights(first.Current.Network), Weights(second.Current.Network));
        Assert.Equal((1000, first.Current.Caught), (second.Current.Games, second.Current.Caught));
        Assert.Equal(first.Current.History, second.Current.History);

        var scores = new List<double>();
        for (var i = 0; i < 200; i++)
        {
            second.StepGame();
            scores.Add(second.Current.Caught);
        }

        Assert.True(scores.Average() > 0.75, $"It forgot how to play: {scores.Average():P0}");
        Assert.Throws<InvalidDataException>(() => new GameTrainingSession(new GameSpec(Neurons: 8), first.Save()));
    }

    [Fact]
    public void TinyGptCarriesOn()
    {
        var spec = new GptSpec();
        var text = TrainingTexts.All[0].Text;
        using var first = new GptTrainingSession(spec, text);
        Assert.Null(first.Save());
        for (var i = 0; i < 60; i++)
        {
            first.Step();
        }

        var saved = ThroughAFile(first.Save()!);
        using var second = new GptTrainingSession(spec, text, saved);
        Assert.Equal((first.Current.Steps, first.Current.Loss), (second.Current.Steps, second.Current.Loss));
        Assert.Equal(first.Current.Samples, second.Current.Samples);
        var tokens = first.Tokeniser.Encode("a cat");
        Assert.Equal(first.Current.Model.Forward(tokens).Scores.Row(0).ToArray(), second.Current.Model.Forward(tokens).Scores.Row(0).ToArray());
        for (var i = 0; i < 10; i++)
        {
            second.Step();
        }

        Assert.InRange(second.Current.Loss, 0, first.Current.Loss * 1.15);
        Assert.Throws<InvalidDataException>(() => new GptTrainingSession(spec, TrainingTexts.All[1].Text, saved)); // other characters
    }
}
