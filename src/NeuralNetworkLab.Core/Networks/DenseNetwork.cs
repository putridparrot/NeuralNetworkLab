using NeuralNetworkLab.Activations;
using NeuralNetworkLab.Initialisers;
using NeuralNetworkLab.Losses;

namespace NeuralNetworkLab.Networks;

/// <summary>A hidden layer's settings.</summary>
public sealed record LayerSpec(int Neurons, ActivationKind Activation);

/// <summary>
/// Layers of neurons, each feeding every neuron in the next. For pictures there can be filters in front of them, and for
/// values in a row, neurons with a memory.
/// <see cref="Forward"/> turns inputs into an answer; <see cref="Backward"/> works out how every weight contributed to
/// the error. An optimiser then does the learning.
/// </summary>
public sealed class DenseNetwork
{
    private DenseNetwork(IReadOnlyList<Layer> layers, Convolution? filters, Recurrent? memory)
    {
        Layers = layers;
        Filters = filters;
        Memory = memory;
        Parameters =
        [
            .. filters is null ? [] : new[] { filters.Weights, filters.Biases },
            .. memory is null ? [] : new[] { memory.Weights, memory.MemoryWeights, memory.Biases },
            .. layers.SelectMany(l => new[] { l.Weights, l.Biases })
        ];
    }

    /// <summary>What looks at the picture first, or null for a network that's given its inputs directly.</summary>
    public Convolution? Filters { get; }

    /// <summary>What reads the values one at a time first, or null for a network that's given them all at once.</summary>
    public Recurrent? Memory { get; }

    /// <summary>The hidden layers, then the output layer.</summary>
    public IReadOnlyList<Layer> Layers { get; }

    public IReadOnlyList<Parameter> Parameters { get; }
    public Layer Output => Layers[^1];
    public int InputCount => Filters?.Inputs.Length ?? Memory?.Inputs.Length ?? Layers[0].InputCount;
    public int ParameterCount => Parameters.Sum(p => p.Count);

    /// <param name="filters">How many filters to put in front, for inputs that are a square picture.</param>
    /// <param name="memory">How many neurons with a memory to put in front instead, for inputs that start with values in a row.</param>
    /// <param name="steps">How many of the inputs are those values.</param>
    /// <param name="skips">Whether signals can skip past each hidden layer that's the same size as the hidden layer before it.</param>
    public static DenseNetwork Create(int inputs, IEnumerable<LayerSpec> hidden, int outputs, ActivationKind outputActivation,
        InitialiserKind initialiser, int seed, int filters = 0, int memory = 0, int steps = 0, bool skips = false)
    {
        var random = new Random(seed);
        var layers = new List<Layer>();
        var front = filters > 0 ? Convolution.Create((int)MathF.Sqrt(inputs), filters, initialiser, random) : null;
        var recurrent = memory > 0 ? Recurrent.Create(steps, memory, inputs - steps, initialiser, random) : null;
        var previous = front?.Outputs.Length ?? recurrent?.Outputs.Length ?? inputs;
        LayerSpec[] sizes = [.. hidden, new LayerSpec(outputs, outputActivation)];
        foreach (var spec in sizes)
        {
            var layer = new Layer(layers.Count, previous, spec.Neurons, spec.Activation, skips && layers.Count > 0 && layers.Count < sizes.Length - 1 && previous == spec.Neurons);
            Initialiser.Fill(layer.Weights, initialiser, random); // biases start at zero
            layers.Add(layer);
            previous = spec.Neurons;
        }

        return new DenseNetwork(layers, front, recurrent);
    }

    /// <summary>Inputs to answer, layer by layer. The result is the output layer's own array: copy it to keep it.</summary>
    /// <param name="inputs">The input values.</param>
    /// <param name="dropout">The share of hidden neurons to switch off at random (training only).</param>
    /// <param name="random">Where dropout's randomness comes from.</param>
    public float[] Forward(ReadOnlySpan<float> inputs, float dropout = 0, Random? random = null)
    {
        Filters?.Forward(inputs);
        Memory?.Forward(inputs);
        return ForwardFrom(0, Filters?.Outputs ?? Memory?.Outputs ?? inputs, dropout, random);
    }

    /// <summary>Runs only the layers from one onwards, as if the layer before it had said <paramref name="signal"/>.</summary>
    public float[] ForwardFrom(int first, ReadOnlySpan<float> signal, float dropout = 0, Random? random = null)
    {
        for (var l = first; l < Layers.Count; l++)
        {
            Layers[l].Forward(signal, Layers[l] == Output ? 0 : dropout, random); // never drop the answer itself
            signal = Layers[l].Outputs;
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

        Filters?.Backward(Layers[0]);
        Memory?.Backward(Layers[0]);
    }

    /// <summary>
    /// The same blame carried one step further, to the inputs: how much each one changes the answer. The weights'
    /// gradients are left alone. Call after <see cref="Forward"/>.
    /// </summary>
    /// <param name="wanted">How much each output's sum counts, such as 1 for one to raise and -1 for one to lower.</param>
    public float[] InputGradients(ReadOnlySpan<float> wanted)
    {
        if (Memory is not null)
        {
            throw new NotSupportedException("A network with a memory has no simple list of inputs to blame.");
        }

        wanted.CopyTo(Output.Deltas);
        for (var l = Layers.Count - 2; l >= 0; l--)
        {
            Layers[l].CollectDeltas(Layers[l + 1]);
        }

        return Filters?.BlameForInputs(Layers[0]) ?? Enumerable.Range(0, InputCount).Select(Layers[0].BlameFor).ToArray();
    }

    public void ClearGradients()
    {
        foreach (var p in Parameters)
        {
            p.ClearGradients();
        }
    }

    public DenseNetwork Clone() => new(Layers.Select(l => l.Clone()).ToArray(), Filters?.Clone(), Memory?.Clone());

    /// <summary>What the first ordinary layer's inputs are called: the network's own, unless a memory reads those first.</summary>
    public IReadOnlyList<string> FirstLayerInputs(IReadOnlyList<string> inputs) => Memory is null ? inputs
        : [.. Enumerable.Range(1, Memory.NeuronCount).Select(n => $"memory {n}"), .. inputs.Skip(Memory.Steps)];
}
