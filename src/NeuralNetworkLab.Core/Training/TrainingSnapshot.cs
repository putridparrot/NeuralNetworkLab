using NeuralNetworkLab.Networks;

namespace NeuralNetworkLab.Training;

/// <summary>A point on the loss chart.</summary>
public readonly record struct LossPoint(int Epoch, double Train, double? Test);

/// <summary>How a layer is doing.</summary>
/// <param name="GradientSize">The average size of its weights' gradients in the last batch: how hard it's being pushed to learn.</param>
/// <param name="DeadNeurons">ReLU neurons that output 0 for every training example, so can't learn.</param>
public readonly record struct LayerHealth(double GradientSize, int DeadNeurons);

/// <summary>The state of training at one moment. Nothing changes it afterwards, so the UI can draw it in its own time.</summary>
public sealed record TrainingSnapshot(DenseNetwork Network, int Epoch, long Steps, double TrainLoss, double? TestLoss,
    double? TrainAccuracy, double? TestAccuracy, IReadOnlyList<LossPoint> History, IReadOnlyList<LayerHealth> Layers, bool Diverged);
