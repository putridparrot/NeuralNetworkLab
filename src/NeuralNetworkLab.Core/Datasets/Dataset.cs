namespace NeuralNetworkLab.Datasets;

/// <summary>One example: what goes in, and the answer that should come out.</summary>
/// <param name="Inputs">The values fed to the network.</param>
/// <param name="Target">The right answer.</param>
/// <param name="Position">Where to draw it: (x, y) for 2D problems, (x, target) for curves.</param>
public sealed record Sample(float[] Inputs, float[] Target, (float X, float Y) Position = default)
{
    /// <summary>The class this example belongs to: the largest target, or for a single output 0 or 1.</summary>
    public int Class => Target.Length == 1 ? (Target[0] >= 0.5f ? 1 : 0) : Array.IndexOf(Target, Target.Max());
}

/// <summary>How to draw a problem.</summary>
public enum ProblemView
{
    /// <summary>Two inputs: the plane, coloured by the answer at every point.</summary>
    Plane,

    /// <summary>One input, one output: a line.</summary>
    Curve,

    /// <summary>Anything else: a table of examples and answers.</summary>
    Table,

    /// <summary>Rows of a file: how it does on them as a whole.</summary>
    Csv,

    /// <summary>Values over time: the forecasts beside what really happened.</summary>
    Series
}

public sealed record Dataset(IReadOnlyList<Sample> Train, IReadOnlyList<Sample> Test, IReadOnlyList<string> InputNames,
    IReadOnlyList<string> OutputNames, ProblemView View, bool IsClassification, bool OneClassPerSample, float Min = -1, float Max = 1)
{
    /// <summary>Whether an answer counts as right (classification only).</summary>
    public bool IsCorrect(ReadOnlySpan<float> output, ReadOnlySpan<float> target)
    {
        if (OneClassPerSample && output.Length > 1)
        {
            return Largest(output) == Largest(target);
        }

        for (var i = 0; i < output.Length; i++)
        {
            if (float.IsNaN(output[i]) || output[i] >= 0.5f != target[i] >= 0.5f)
            {
                return false;
            }
        }

        return true;
    }

    public static int Largest(ReadOnlySpan<float> values)
    {
        var best = 0;
        for (var i = 1; i < values.Length; i++)
        {
            if (values[i] > values[best])
            {
                best = i;
            }
        }

        return best;
    }
}
