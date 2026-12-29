using NeuralNetworkLab.Activations;
using NeuralNetworkLab.Initialisers;
using NeuralNetworkLab.Losses;

namespace NeuralNetworkLab.Networks;

/// <summary>A hidden layer's settings.</summary>
public sealed record LayerSpec(int Neurons, ActivationKind Activation);

/// <summary>
/// A fully connected network: layers of neurons, each feeding every neuron in the next.
/// <see cref="Forward"/> turns inputs into an answer; <see cref="Backward"/> works out how every weight contributed to
/// the error. An optimiser then does the learning.
/// </summary>
public sealed class DenseNetwork
{
    private DenseNetwork(IReadOnlyList<Layer> layers)
    {
        Layers = layers;
        Parameters = layers.SelectMany(l => new[] { l.Weights, l.Biases }).ToArray();
    }

    /// <summary>The hidden layers, then the output layer.</summary>
    public IReadOnlyList<Layer> Layers { get; }

    public IReadOnlyList<Parameter> Parameters { get; }
    public Layer Output => Layers[^1];
    public int InputCount => Layers[0].InputCount;
    public int ParameterCount => Parameters.Sum(p => p.Count);

    public static DenseNetwork Create(int inputs, IEnumerable<LayerSpec> hidden, int outputs, ActivationKind outputActivation,
        InitialiserKind initialiser, int seed)
    {
        var random = new Random(seed);
        var layers = new List<Layer>();
        var previous = inputs;
        foreach (var spec in hidden.Append(new LayerSpec(outputs, outputActivation)))
        {
            var layer = new Layer(layers.Count, previous, spec.Neurons, spec.Activation);
            Initialiser.Fill(layer.Weights, initialiser, random); // biases start at zero
            layers.Add(layer);
            previous = spec.Neurons;
        }

        return new DenseNetwork(layers);
    }

    /// <summary>Inputs to answer, layer by layer. The result is the output layer's own array: copy it to keep it.</summary>
    /// <param name="inputs">The input values.</param>
    /// <param name="dropout">The share of hidden neurons to switch off at random (training only).</param>
    /// <param name="random">Where dropout's randomness comes from.</param>
    public float[] Forward(ReadOnlySpan<float> inputs, float dropout = 0, Random? random = null)
    {
        var signal = inputs;
        foreach (var layer in Layers)
        {
            layer.Forward(signal, layer == Output ? 0 : dropout, random); // never drop the answer itself
            signal = layer.Outputs;
        }

        return Output.Outputs;
    }

    /// <summary>
    /// Backpropagation: from the error at the output, back through the layers, adding each weight's share to its
    /// gradient. Call after <see cref="Forward"/>.
    /// </summary>
    public void Backward(ReadOnlySpan<float> target, LossKind loss)
    {
        Loss.OutputDeltas(loss, Output.Activation, Output.Sums, Output.Outputs, target, Output.Deltas);
        Output.AddGradients();
        for (var l = Layers.Count - 2; l >= 0; l--)
        {
            Layers[l].CollectDeltas(Layers[l + 1]);
            Layers[l].AddGradients();
        }
    }

    public void ClearGradients()
    {
        foreach (var p in Parameters)
        {
            p.ClearGradients();
        }
    }

    public DenseNetwork Clone() => new(Layers.Select(l => l.Clone()).ToArray());
}
