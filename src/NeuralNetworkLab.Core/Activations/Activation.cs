namespace NeuralNetworkLab.Activations;

public enum ActivationKind
{
    Linear,
    Sigmoid,
    Tanh,
    ReLU,
    LeakyReLU,
    Elu,
    Gelu,

    /// <summary>Output layers only: turns the whole layer into probabilities that add up to 1.</summary>
    Softmax
}

/// <summary>
/// Activation functions: what a neuron does with its weighted sum. Without a curve or a bend here, stacked layers would
/// collapse into one straight-line function however many there were.
/// </summary>
public static class Activation
{
    private const float LeakySlope = 0.01f;

    /// <summary>The choices for a hidden layer.</summary>
    public static readonly IReadOnlyList<ActivationKind> Hidden =
    [
        ActivationKind.Linear, ActivationKind.Sigmoid, ActivationKind.Tanh, ActivationKind.ReLU,
        ActivationKind.LeakyReLU, ActivationKind.Elu, ActivationKind.Gelu
    ];

    public static string Name(ActivationKind kind) => kind switch
    {
        ActivationKind.LeakyReLU => "Leaky ReLU",
        ActivationKind.Elu => "ELU",
        ActivationKind.Gelu => "GELU",
        _ => kind.ToString()
    };

    public static string Formula(ActivationKind kind) => kind switch
    {
        ActivationKind.Linear => "z",
        ActivationKind.Sigmoid => "1 / (1 + e^-z)",
        ActivationKind.Tanh => "tanh(z)",
        ActivationKind.ReLU => "max(0, z)",
        ActivationKind.LeakyReLU => "z if z > 0, else 0.01 z",
        ActivationKind.Elu => "z if z > 0, else e^z - 1",
        ActivationKind.Gelu => "z x (chance a normal value is below z)",
        ActivationKind.Softmax => "e^z / sum of every e^z in the layer",
        _ => string.Empty
    };

    /// <summary>The neuron's output for the weighted sum <paramref name="z"/>.</summary>
    public static float Apply(ActivationKind kind, float z) => kind switch
    {
        ActivationKind.Linear => z,
        ActivationKind.Sigmoid => Sigmoid(z),
        ActivationKind.Tanh => MathF.Tanh(z),
        ActivationKind.ReLU => MathF.Max(0, z),
        ActivationKind.LeakyReLU => z > 0 ? z : LeakySlope * z,
        ActivationKind.Elu => z > 0 ? z : MathF.Exp(z) - 1,
        ActivationKind.Gelu => 0.5f * z * (1 + MathF.Tanh(GeluInner(z))),
        _ => throw new ArgumentException($"{kind} works on a whole layer, not one value.", nameof(kind))
    };

    /// <summary>The slope at <paramref name="z"/>: how strongly a change in the sum shows in the output.</summary>
    public static float Derivative(ActivationKind kind, float z)
    {
        switch (kind)
        {
            case ActivationKind.Linear:
                return 1;
            case ActivationKind.Sigmoid:
                var s = Sigmoid(z);
                return s * (1 - s);
            case ActivationKind.Tanh:
                var t = MathF.Tanh(z);
                return 1 - t * t;
            case ActivationKind.ReLU:
                return z > 0 ? 1 : 0;
            case ActivationKind.LeakyReLU:
                return z > 0 ? 1 : LeakySlope;
            case ActivationKind.Elu:
                return z > 0 ? 1 : MathF.Exp(z);
            case ActivationKind.Gelu:
                var inner = MathF.Tanh(GeluInner(z));
                var innerSlope = MathF.Sqrt(2 / MathF.PI) * (1 + 3 * 0.044715f * z * z);
                return 0.5f * (1 + inner) + 0.5f * z * (1 - inner * inner) * innerSlope;
            default:
                throw new ArgumentException($"{kind} works on a whole layer, not one value.", nameof(kind));
        }
    }

    /// <summary>Probabilities from scores. The largest score is taken off first so e^z can't overflow.</summary>
    public static void Softmax(ReadOnlySpan<float> scores, Span<float> probabilities)
    {
        var max = float.NegativeInfinity;
        foreach (var score in scores)
        {
            max = MathF.Max(max, score);
        }

        var total = 0f;
        for (var i = 0; i < scores.Length; i++)
        {
            probabilities[i] = MathF.Exp(scores[i] - max);
            total += probabilities[i];
        }

        for (var i = 0; i < scores.Length; i++)
        {
            probabilities[i] /= total;
        }
    }

    private static float Sigmoid(float z) => 1 / (1 + MathF.Exp(-z));

    // the usual tanh approximation of GELU
    private static float GeluInner(float z) => MathF.Sqrt(2 / MathF.PI) * (z + 0.044715f * z * z * z);
}
