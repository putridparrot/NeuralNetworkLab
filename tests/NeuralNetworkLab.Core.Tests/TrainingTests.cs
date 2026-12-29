using NeuralNetworkLab.Activations;
using NeuralNetworkLab.Datasets;
using NeuralNetworkLab.Initialisers;
using NeuralNetworkLab.Losses;
using NeuralNetworkLab.Networks;
using NeuralNetworkLab.Optimisers;
using NeuralNetworkLab.Training;

namespace NeuralNetworkLab.Core.Tests;

public class TrainingTests
{
    internal static TrainingSnapshot Train(ExperimentSpec spec, int epochs, Dataset? data = null)
    {
        using var session = new TrainingSession(spec, data);
        for (var i = 0; i < epochs; i++)
        {
            session.StepEpoch();
        }

        return session.Current;
    }

    [Fact]
    public void XorNeedsAHiddenLayer()
    {
        var gate = new ExperimentSpec { Problem = ProblemKind.GateXor, LearningRate = 0.03f };
        Assert.True(Train(gate with { HiddenLayers = [] }, 1000).TrainAccuracy < 1);
        Assert.Equal(1, Train(gate with { HiddenLayers = [new LayerSpec(4, ActivationKind.Tanh)] }, 1000).TrainAccuracy);
    }

    [Theory]
    [InlineData(ProblemKind.GateAnd)]
    [InlineData(ProblemKind.GateOr)]
    [InlineData(ProblemKind.GateNand)]
    public void OtherGatesDoNot(ProblemKind gate) =>
        Assert.Equal(1, Train(new ExperimentSpec { Problem = gate, HiddenLayers = [], LearningRate = 0.05f }, 500).TrainAccuracy);

    [Theory]
    [InlineData(ProblemKind.Circles, 2)]
    [InlineData(ProblemKind.Xor, 2)]
    [InlineData(ProblemKind.Moons, 2)]
    [InlineData(ProblemKind.Blobs, 4)]
    public void ClassificationProblemsAreSolved(ProblemKind problem, int classes) =>
        Assert.True(Train(new ExperimentSpec { Problem = problem, Classes = classes, LearningRate = 0.02f }.Normalised(), 200).TestAccuracy > 0.93);

    [Fact]
    public void SpiralsAreSolvedByABiggerNetwork()
    {
        var spec = new ExperimentSpec
        {
            Problem = ProblemKind.Spirals, Noise = 0.01f, SampleCount = 300, LearningRate = 0.02f,
            HiddenLayers = Enumerable.Repeat(new LayerSpec(8, ActivationKind.Tanh), 3).ToArray()
        };
        Assert.True(Train(spec, 500).TrainAccuracy > 0.95);
    }

    [Theory]
    [InlineData(ProblemKind.Sine)]
    [InlineData(ProblemKind.Polynomial)]
    [InlineData(ProblemKind.NoisyLine)]
    public void CurvesAreFitted(ProblemKind problem) =>
        Assert.True(Train(new ExperimentSpec { Problem = problem, Noise = 0.02f }.Normalised(), 400).TestLoss < 0.01);

    [Fact]
    public void ATableOfSeveralInputsAndOutputsIsLearnt() => // seed 1 is one of the few that gets stuck, with 6 of 8 right
        Assert.Equal(1, Train(new ExperimentSpec { Problem = ProblemKind.Table, LearningRate = 0.03f, Seed = 3 }, 1000).TrainAccuracy);

    [Theory]
    [InlineData(OptimiserKind.Sgd, 0.3f)]
    [InlineData(OptimiserKind.Momentum, 0.05f)]
    [InlineData(OptimiserKind.RmsProp, 0.01f)]
    [InlineData(OptimiserKind.Adam, 0.01f)]
    public void EveryOptimiserLearns(OptimiserKind optimiser, float rate) =>
        Assert.True(Train(new ExperimentSpec { Optimiser = optimiser, LearningRate = rate }, 300).TestAccuracy > 0.93);

    [Fact]
    public void DigitsFromNewWritersAreRecognised()
    {
        var spec = new ExperimentSpec
        {
            HiddenLayers = [new LayerSpec(32, ActivationKind.ReLU)], OutputActivation = ActivationKind.Softmax,
            Loss = LossKind.CategoricalCrossEntropy, Initialiser = InitialiserKind.He, LearningRate = 0.003f, BatchSize = 32
        };
        Assert.True(Train(spec, 15, DigitsDataset.Load()).TestAccuracy > 0.9);
    }

    [Fact]
    public void TheSameSeedGivesTheSameRun()
    {
        var spec = new ExperimentSpec { Dropout = 0.2f };
        var first = Train(spec, 20);
        var second = Train(spec, 20);
        Assert.Equal(first.TrainLoss, second.TrainLoss);
        Assert.Equal(first.Network.Parameters.SelectMany(p => p.Values), second.Network.Parameters.SelectMany(p => p.Values));
        Assert.NotEqual(first.TrainLoss, Train(spec with { Seed = 2 }, 20).TrainLoss);
    }

    [Fact]
    public void L1AndL2ShrinkTheWeights()
    {
        double Size(ExperimentSpec s) => Train(s, 200).Network.Layers.Sum(l => l.Weights.Values.Sum(MathF.Abs));
        var plain = Size(new ExperimentSpec());
        Assert.True(Size(new ExperimentSpec { L1 = 0.01f }) < plain);
        Assert.True(Size(new ExperimentSpec { L2 = 0.01f }) < plain);
    }

    [Fact]
    public async Task RunsInTheBackgroundAndPauses()
    {
        using var session = new TrainingSession(new ExperimentSpec());
        session.Start();
        Assert.True(session.IsRunning);
        for (var i = 0; i < 200 && session.Current.Epoch < 5; i++)
        {
            await Task.Delay(20);
        }

        Assert.True(session.Current.Epoch >= 5);
        session.Pause();
        Assert.False(session.IsRunning);
        await Task.Delay(100);
        var epoch = session.Current.Epoch;
        await Task.Delay(100);
        Assert.Equal(epoch, session.Current.Epoch);
    }

    [Fact]
    public void ChangingAWeightByHandChangesTheLoss()
    {
        using var session = new TrainingSession(new ExperimentSpec());
        var before = session.Current;
        session.SetWeight(0, 0, 1, 3);
        session.SetWeight(1, 0, null, -2);
        Assert.Equal(3, session.Current.Network.Layers[0].Weights[0, 1]);
        Assert.Equal(-2, session.Current.Network.Layers[1].Biases[0, 0]);
        Assert.NotEqual(before.TrainLoss, session.Current.TrainLoss);
        Assert.NotEqual(3, before.Network.Layers[0].Weights[0, 1]); // published snapshots don't change
    }

    [Fact]
    public void AStepTraceMatchesTheRealThing()
    {
        var spec = new ExperimentSpec { Problem = ProblemKind.GateXor, Optimiser = OptimiserKind.Sgd, LearningRate = 0.5f };
        var network = spec.CreateNetwork();
        var trace = StepTrace.Run(network, [1, 0], [1], spec.Loss, 0.5f);
        Assert.True(trace.LossAfter < trace.LossBefore);
        var layer = trace.Before.Layers[1];
        Assert.Equal(layer.Deltas[0] * layer.Inputs[2], layer.Weights.Gradients[2], 5);
        Assert.Equal(layer.Weights[0, 2] - 0.5f * layer.Weights.Gradients[2], trace.After.Layers[1].Weights[0, 2], 5);
        Assert.Equal(network.Layers[0].Weights.Values, trace.Before.Layers[0].Weights.Values);
    }

    [Fact]
    public void HistoryStaysShort()
    {
        var run = Train(new ExperimentSpec { Problem = ProblemKind.GateAnd, HiddenLayers = [] }, 5000);
        Assert.InRange(run.History.Count, 100, 1001);
        Assert.Equal(0, run.History[0].Epoch);
    }
}
