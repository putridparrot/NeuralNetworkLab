using NeuralNetworkLab.Activations;

namespace NeuralNetworkLab.Losses;

public enum LossKind
{
    MeanSquaredError,
    BinaryCrossEntropy,
    CategoricalCrossEntropy
}

/// <summary>Loss functions: one number for how wrong an answer is. Training is nothing more than making it smaller.</summary>
public static class Loss
{
    // keeps log() away from zero when the network is certain and wrong
    private const float Tiny = 1e-7f;

    public static string Name(LossKind kind) => kind switch
    {
        LossKind.MeanSquaredError => "Mean squared error",
        LossKind.BinaryCrossEntropy => "Binary cross-entropy",
        _ => "Categorical cross-entropy"
    };

    /// <summary>Cross-entropy reads outputs as probabilities, so it needs an activation that produces them.</summary>
    public static bool Fits(LossKind loss, ActivationKind output) => loss switch
    {
        LossKind.BinaryCrossEntropy => output == ActivationKind.Sigmoid,
        LossKind.CategoricalCrossEntropy => output == ActivationKind.Softmax,
        _ => true
    };

    public static double Value(LossKind kind, ReadOnlySpan<float> output, ReadOnlySpan<float> target)
    {
        double total = 0;
        for (var i = 0; i < output.Length; i++)
        {
            double a = output[i], y = target[i];
            total += kind switch
            {
                LossKind.MeanSquaredError => (a - y) * (a - y),
                // Math.Max rather than Clamp: NaN must stay NaN, so a run that blew up is noticed
                LossKind.BinaryCrossEntropy => -(y * Math.Log(Math.Max(a, Tiny)) + (1 - y) * Math.Log(Math.Max(1 - a, Tiny))),
                _ => -y * Math.Log(Math.Max(a, Tiny))
            };
        }

        return kind == LossKind.CategoricalCrossEntropy ? total : total / output.Length;
    }

    /// <summary>
    /// Where backpropagation starts: how the loss changes with each output neuron's weighted sum.
    /// Cross-entropy paired with its matching activation simplifies to (output - target).
    /// </summary>
    public static void OutputDeltas(LossKind kind, ActivationKind activation, ReadOnlySpan<float> sums,
        ReadOnlySpan<float> output, ReadOnlySpan<float> target, Span<float> deltas)
    {
        if (!Fits(kind, activation))
        {
            throw new ArgumentException($"{Name(kind)} can't be used with a {Activation.Name(activation)} output.");
        }

        var n = output.Length;
        if (kind != LossKind.MeanSquaredError)
        {
            var scale = kind == LossKind.BinaryCrossEntropy ? 1f / n : 1f;
            for (var i = 0; i < n; i++)
            {
                deltas[i] = (output[i] - target[i]) * scale;
            }

            return;
        }

        if (activation == ActivationKind.Softmax)
        {
            // every softmax output depends on every sum: d a[j] / d z[i] = a[j] * ((i == j ? 1 : 0) - a[i])
            var weighted = 0f;
            for (var j = 0; j < n; j++)
            {
                weighted += 2f / n * (output[j] - target[j]) * output[j];
            }

            for (var i = 0; i < n; i++)
            {
                deltas[i] = 2f / n * (output[i] - target[i]) * output[i] - weighted * output[i];
            }

            return;
        }

        for (var i = 0; i < n; i++)
        {
            deltas[i] = 2f / n * (output[i] - target[i]) * Activation.Derivative(activation, sums[i]);
        }
    }
}
