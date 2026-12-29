using NeuralNetworkLab.Networks;

namespace NeuralNetworkLab.Initialisers;

public enum InitialiserKind
{
    Zeros,
    SmallRandom,
    Xavier,
    He
}

/// <summary>
/// The weights a network starts from. They need to differ (or every neuron learns the same thing) and to be a sensible
/// size (or signals shrink or explode on their way through the layers).
/// </summary>
public static class Initialiser
{
    public static string Name(InitialiserKind kind) => kind switch
    {
        InitialiserKind.Zeros => "All zeros",
        InitialiserKind.SmallRandom => "Small random",
        _ => kind.ToString()
    };

    /// <summary>Fills a weights matrix of (neurons x inputs).</summary>
    public static void Fill(Parameter weights, InitialiserKind kind, Random random)
    {
        float inputs = weights.Columns, outputs = weights.Rows;
        var spread = kind switch
        {
            InitialiserKind.Zeros => 0f,
            InitialiserKind.SmallRandom => 0.05f,
            InitialiserKind.Xavier => MathF.Sqrt(2 / (inputs + outputs)),
            _ => MathF.Sqrt(2 / inputs)
        };

        for (var i = 0; i < weights.Count; i++)
        {
            weights.Values[i] = spread * Gaussian(random);
        }
    }

    /// <summary>A random number from the bell curve with mean 0 and standard deviation 1 (Box-Muller).</summary>
    public static float Gaussian(Random random)
    {
        var u = 1 - random.NextDouble(); // never 0, so the log is finite
        var v = random.NextDouble();
        return (float)(Math.Sqrt(-2 * Math.Log(u)) * Math.Cos(2 * Math.PI * v));
    }
}
