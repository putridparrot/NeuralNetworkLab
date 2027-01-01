using NeuralNetworkLab.Activations;
using NeuralNetworkLab.Datasets;
using NeuralNetworkLab.Initialisers;
using NeuralNetworkLab.Losses;
using NeuralNetworkLab.Networks;

namespace NeuralNetworkLab.Language;

/// <summary>
/// Guesses a missing word from the words around it. Each word is looked up in a table of numbers, its embedding, and
/// those go into an ordinary network. The table is learnt like any other weights, by passing the blame one step further back.
/// </summary>
public sealed class WordNetwork
{
    /// <summary>Numbers for each word: two, so they can be drawn on a map as they are.</summary>
    public const int Size = 2;

    /// <summary>How many words it sees on each side of the gap.</summary>
    public const int Reach = 2;

    private const int Neurons = 24;
    private readonly DenseNetwork _network;

    private WordNetwork(Parameter embeddings, DenseNetwork network)
    {
        (Embeddings, _network) = (embeddings, network);
        Parameters = [embeddings, .. network.Parameters];
    }

    /// <summary>One row for each word.</summary>
    public Parameter Embeddings { get; }

    public IReadOnlyList<Parameter> Parameters { get; }

    public static WordNetwork Create(int words, int seed)
    {
        var random = new Random(seed);
        var embeddings = new Parameter("Embeddings", words, Size);
        for (var i = 0; i < embeddings.Count; i++)
        {
            embeddings.Values[i] = 0.2f * (2 * random.NextSingle() - 1); // a small huddle in the middle
        }

        return new WordNetwork(embeddings, DenseNetwork.Create(2 * Reach * Size, [new LayerSpec(Neurons, ActivationKind.Tanh)], words, ActivationKind.Softmax, InitialiserKind.Xavier, seed));
    }

    /// <summary>How likely each word is to be the missing one.</summary>
    /// <param name="around">The words before the gap, then the ones after it.</param>
    public float[] Guess(ReadOnlySpan<int> around)
    {
        Span<float> inputs = stackalloc float[around.Length * Size];
        for (var i = 0; i < around.Length; i++)
        {
            Embeddings.Values.AsSpan(around[i] * Size, Size).CopyTo(inputs[(i * Size)..]);
        }

        return _network.Forward(inputs);
    }

    /// <summary>Adds one example's gradients. Call after <see cref="Guess"/> with the same words around.</summary>
    /// <returns>The loss.</returns>
    public double Learn(ReadOnlySpan<int> around, int missing)
    {
        var target = new float[Embeddings.Rows];
        target[missing] = 1;
        var output = _network.Output.Outputs;
        var loss = Loss.Value(LossKind.CategoricalCrossEntropy, output, target);
        _network.Backward(target, LossKind.CategoricalCrossEntropy);

        // the blame for its inputs goes to the numbers of the words they came from
        var blame = _network.InputGradients([.. output.Select((said, i) => said - target[i])]);
        for (var i = 0; i < blame.Length; i++)
        {
            Embeddings.Gradients[around[i / Size] * Size + i % Size] += blame[i];
        }

        return loss;
    }

    /// <summary>How far apart two words are on the map.</summary>
    public float Distance(int a, int b) => MathF.Sqrt(Enumerable.Range(0, Size).Select(i => Embeddings[a, i] - Embeddings[b, i]).Sum(d => d * d));

    public void ClearGradients()
    {
        foreach (var parameter in Parameters)
        {
            parameter.ClearGradients();
        }
    }

    public WordNetwork Clone() => new(Embeddings.Clone(), _network.Clone());
}
