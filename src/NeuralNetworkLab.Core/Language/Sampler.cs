using NeuralNetworkLab.Activations;

namespace NeuralNetworkLab.Language;

/// <summary>Chooses the next token from the model's scores, and so writes text one token at a time.</summary>
public static class Sampler
{
    /// <summary>
    /// The chance of each token. A low <paramref name="temperature"/> exaggerates the favourites (safe, repetitive); a high
    /// one evens them out (surprising, garbled). 0 always takes the favourite. <paramref name="topK"/> rules out all but the best few.
    /// </summary>
    public static float[] Probabilities(float[] scores, float temperature, int topK)
    {
        var chances = new float[scores.Length];
        if (temperature <= 0)
        {
            chances[Datasets.Dataset.Largest(scores)] = 1;
            return chances;
        }

        var cutOff = topK > 0 && topK < scores.Length ? scores.OrderDescending().ElementAt(topK - 1) : float.NegativeInfinity;
        var adjusted = scores.Select(s => s < cutOff ? float.NegativeInfinity : s / temperature).ToArray();
        Activation.Softmax(adjusted, chances);
        return chances;
    }

    public static int Pick(float[] chances, Random random)
    {
        var point = random.NextDouble();
        for (var i = 0; i < chances.Length; i++)
        {
            point -= chances[i];
            if (point < 0)
            {
                return i;
            }
        }

        return Datasets.Dataset.Largest(chances); // rounding left a sliver over
    }

    /// <summary>Continues <paramref name="prompt"/> until <paramref name="stop"/>, the length limit or cancellation.</summary>
    public static IEnumerable<int> Generate(TinyGpt model, IReadOnlyList<int> prompt, int length, float temperature, int topK, Random random, int? stop = null)
    {
        var tokens = prompt.ToList();
        for (var i = 0; i < length; i++)
        {
            var next = Pick(Probabilities(model.NextScores(tokens), temperature, topK), random);
            if (next == stop)
            {
                yield break;
            }

            tokens.Add(next);
            yield return next;
        }
    }
}
