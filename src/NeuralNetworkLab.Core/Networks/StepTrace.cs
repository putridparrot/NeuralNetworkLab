using NeuralNetworkLab.Losses;

namespace NeuralNetworkLab.Networks;

/// <summary>
/// One training step on one example with every intermediate number kept, for the step-by-step view.
/// </summary>
/// <param name="Before">The network after the forward and backward passes, before the update: sums, outputs, deltas and gradients.</param>
/// <param name="After">The same network with the weights moved.</param>
public sealed record StepTrace(float[] Inputs, float[] Target, float LearningRate, LossKind LossKind, DenseNetwork Before,
    DenseNetwork After, double LossBefore, double LossAfter)
{
    /// <summary>Runs one plain gradient descent step on a copy; <paramref name="network"/> isn't changed.</summary>
    public static StepTrace Run(DenseNetwork network, float[] inputs, float[] target, LossKind loss, float learningRate)
    {
        var before = network.Clone();
        before.ClearGradients();
        var lossBefore = Loss.Value(loss, before.Forward(inputs), target);
        before.Backward(target, loss);

        var after = before.Clone();
        new Optimisers.Sgd().Update(after.Parameters, learningRate);
        var lossAfter = Loss.Value(loss, after.Forward(inputs), target);

        return new StepTrace(inputs, target, learningRate, loss, before, after, lossBefore, lossAfter);
    }
}
