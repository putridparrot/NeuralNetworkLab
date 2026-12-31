using NeuralNetworkLab.Activations;

namespace NeuralNetworkLab.Networks;

/// <summary>
/// A layer of neurons, each connected to every input. It keeps the numbers from its last pass, because
/// backpropagation needs them (and the lab shows them).
/// </summary>
public sealed class Layer
{
    public Layer(int index, int inputs, int neurons, ActivationKind activation, bool skips = false)
        : this(new Parameter($"Layer {index + 1} weights", neurons, inputs), new Parameter($"Layer {index + 1} biases", neurons, 1), activation, skips)
    {
    }

    private Layer(Parameter weights, Parameter biases, ActivationKind activation, bool skips)
    {
        if (skips && weights.Rows != weights.Columns)
        {
            throw new ArgumentException("Only a layer with as many neurons as inputs can add its inputs to its outputs.", nameof(skips));
        }

        Skips = skips;
        Weights = weights;
        Biases = biases;
        Activation = activation;
        Inputs = new float[weights.Columns];
        Sums = new float[weights.Rows];
        Outputs = new float[weights.Rows];
        Deltas = new float[weights.Rows];
        Kept = new float[weights.Rows];
        SkippedBlame = new float[weights.Rows];
    }

    /// <summary>One row per neuron, one column per input.</summary>
    public Parameter Weights { get; }

    public Parameter Biases { get; }
    public ActivationKind Activation { get; }

    /// <summary>Whether each neuron adds the input beside it to what it says: a skip connection, letting signals past the layer.</summary>
    public bool Skips { get; }
    public int InputCount => Weights.Columns;
    public int NeuronCount => Weights.Rows;

    /// <summary>What came in on the last forward pass.</summary>
    public float[] Inputs { get; }

    /// <summary>Each neuron's weighted sum of its inputs plus its bias, usually written z.</summary>
    public float[] Sums { get; }

    /// <summary>Each neuron's output, usually written a: the activation of its sum, plus the input beside it if the layer <see cref="Skips"/>.</summary>
    public float[] Outputs { get; }

    /// <summary>How the loss changes with each neuron's sum, found on the last backward pass.</summary>
    public float[] Deltas { get; }

    /// <summary>Dropout's scale per neuron: 0 when it was switched off for this pass, otherwise 1 / (1 - rate), or 1 without dropout.</summary>
    internal float[] Kept { get; }

    /// <summary>With a skip, the blame that goes straight past the layer to each input: how the loss changes with the output it was added to.</summary>
    public float[] SkippedBlame { get; }

    public void Forward(ReadOnlySpan<float> inputs, float dropout = 0, Random? random = null)
    {
        inputs.CopyTo(Inputs);
        for (var n = 0; n < NeuronCount; n++)
        {
            var sum = Biases.Values[n];
            var row = Weights.Values.AsSpan(n * InputCount, InputCount);
            for (var i = 0; i < row.Length; i++)
            {
                sum += row[i] * Inputs[i];
            }

            Sums[n] = sum;
        }

        if (Activation == ActivationKind.Softmax)
        {
            Activations.Activation.Softmax(Sums, Outputs);
        }
        else
        {
            for (var n = 0; n < NeuronCount; n++)
            {
                Outputs[n] = Activations.Activation.Apply(Activation, Sums[n]);
            }
        }

        for (var n = 0; n < NeuronCount; n++)
        {
            Kept[n] = dropout > 0 && random is not null ? (random.NextSingle() < dropout ? 0 : 1 / (1 - dropout)) : 1;
            Outputs[n] *= Kept[n];
            if (Skips)
            {
                Outputs[n] += Inputs[n]; // even for a neuron that dropout switched off
            }
        }
    }

    /// <summary>
    /// What each input did to one neuron's sum on the last forward pass: the input times its weight. Together with the
    /// neuron's bias, they add up to the sum.
    /// </summary>
    public float[] PushesOn(int neuron) => Inputs.Select((input, i) => input * Weights[neuron, i]).ToArray();

    /// <summary>
    /// Blame passed back from the next layer: each neuron collects the next layer's deltas through the weights that
    /// carried its output there, then multiplies by its own slope.
    /// </summary>
    public void CollectDeltas(Layer next)
    {
        for (var n = 0; n < NeuronCount; n++)
        {
            var blame = next.BlameFor(n);
            SkippedBlame[n] = Skips ? blame : 0;
            Deltas[n] = blame * Kept[n] * Activations.Activation.Derivative(Activation, Sums[n]);
        }
    }

    /// <summary>How the loss changes with one of this layer's inputs: every neuron's delta, through the weight it gave that input, and whatever skipped the layer.</summary>
    internal float BlameFor(int input)
    {
        var blame = Skips ? SkippedBlame[input] : 0;
        for (var n = 0; n < NeuronCount; n++)
        {
            blame += Weights.Values[n * InputCount + input] * Deltas[n];
        }

        return blame;
    }

    /// <summary>A weight's gradient is its neuron's delta times the input it carries. Adds to what's there, for batches.</summary>
    public void AddGradients()
    {
        for (var n = 0; n < NeuronCount; n++)
        {
            var delta = Deltas[n];
            Biases.Gradients[n] += delta;
            var row = Weights.Gradients.AsSpan(n * InputCount, InputCount);
            for (var i = 0; i < row.Length; i++)
            {
                row[i] += delta * Inputs[i];
            }
        }
    }

    public Layer Clone()
    {
        var copy = new Layer(Weights.Clone(), Biases.Clone(), Activation, Skips);
        Inputs.CopyTo(copy.Inputs, 0);
        Sums.CopyTo(copy.Sums, 0);
        Outputs.CopyTo(copy.Outputs, 0);
        Deltas.CopyTo(copy.Deltas, 0);
        Kept.CopyTo(copy.Kept, 0);
        SkippedBlame.CopyTo(copy.SkippedBlame, 0);
        return copy;
    }
}
