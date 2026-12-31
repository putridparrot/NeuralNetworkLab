using NeuralNetworkLab.Initialisers;

namespace NeuralNetworkLab.Networks;

/// <summary>
/// Neurons with a memory, for values that come one after another. They read one value at a time. Each neuron sees the new
/// value and what every one of them said last time, and uses the same weights at every step, so how far back it looks
/// doesn't change how many weights there are. What's in the memory after the last value goes on to the ordinary layers.
/// </summary>
public sealed class Recurrent
{
    private Recurrent(int steps, int others, Parameter weights, Parameter memoryWeights, Parameter biases)
    {
        Steps = steps;
        Others = others;
        Weights = weights;
        MemoryWeights = memoryWeights;
        Biases = biases;
        Inputs = new float[steps + others];
        States = new float[(steps + 1) * biases.Rows];
        Deltas = new float[(steps + 1) * biases.Rows];
        Outputs = new float[biases.Rows + others];
    }

    public Recurrent(int steps, int neurons, int others = 0)
        : this(steps, others, new Parameter("Memory input weights", neurons, 1), new Parameter("Memory weights", neurons, neurons), new Parameter("Memory biases", neurons, 1))
    {
    }

    /// <summary>How many values it reads, one after another.</summary>
    public int Steps { get; }

    /// <summary>Inputs that aren't part of the sequence. They skip the memory and go straight to the first ordinary layer.</summary>
    public int Others { get; }

    public int NeuronCount => Biases.Rows;

    /// <summary>What each neuron makes of the new value.</summary>
    public Parameter Weights { get; }

    /// <summary>What each neuron (row) makes of what each one (column) said last time.</summary>
    public Parameter MemoryWeights { get; }

    public Parameter Biases { get; }

    /// <summary>The values from the last forward pass, earliest first, then the others.</summary>
    public float[] Inputs { get; }

    /// <summary>What was in the memory after each step, one row a step. The first row is before any, when it's empty.</summary>
    public float[] States { get; }

    /// <summary>The blame at each step from the last backward pass, laid out like <see cref="States"/>.</summary>
    public float[] Deltas { get; }

    /// <summary>The memory after the last value, then the others: what the next layer is given.</summary>
    public float[] Outputs { get; }

    public static Recurrent Create(int steps, int neurons, int others, InitialiserKind initialiser, Random random)
    {
        var made = new Recurrent(steps, neurons, others);
        Initialiser.Fill(made.Weights, initialiser, random);
        Initialiser.Fill(made.MemoryWeights, initialiser, random);
        return made;
    }

    /// <summary>What's in the memory after so many values.</summary>
    public ReadOnlySpan<float> StateAfter(int step) => States.AsSpan(step * NeuronCount, NeuronCount);

    public void Forward(ReadOnlySpan<float> inputs)
    {
        inputs.CopyTo(Inputs);
        for (var step = 1; step <= Steps; step++)
        {
            var before = StateAfter(step - 1);
            for (var n = 0; n < NeuronCount; n++)
            {
                var sum = Biases.Values[n] + Weights.Values[n] * Inputs[step - 1];
                for (var m = 0; m < NeuronCount; m++)
                {
                    sum += MemoryWeights[n, m] * before[m];
                }

                States[step * NeuronCount + n] = MathF.Tanh(sum);
            }
        }

        StateAfter(Steps).CopyTo(Outputs);
        Inputs.AsSpan(Steps).CopyTo(Outputs.AsSpan(NeuronCount));
    }

    /// <summary>
    /// Backpropagation through time. It's ordinary backpropagation with a layer for each step: blame comes from the first
    /// ordinary layer to the last step, then goes back one step at a time. The steps share their weights, so a weight's
    /// gradient is the sum over all of them.
    /// </summary>
    public void Backward(Layer next)
    {
        Array.Clear(Deltas);
        for (var step = Steps; step >= 1; step--)
        {
            for (var n = 0; n < NeuronCount; n++)
            {
                var blame = 0f;
                if (step == Steps)
                {
                    blame = next.BlameFor(n);
                }
                else
                {
                    for (var later = 0; later < NeuronCount; later++)
                    {
                        blame += MemoryWeights[later, n] * Deltas[(step + 1) * NeuronCount + later];
                    }
                }

                var said = States[step * NeuronCount + n];
                var delta = Deltas[step * NeuronCount + n] = blame * (1 - said * said); // tanh's slope
                Weights.Gradients[n] += delta * Inputs[step - 1];
                Biases.Gradients[n] += delta;
                for (var m = 0; m < NeuronCount; m++)
                {
                    MemoryWeights.Gradients[n * NeuronCount + m] += delta * States[(step - 1) * NeuronCount + m];
                }
            }
        }
    }

    /// <summary>How much blame reached each step on the last backward pass, earliest first.</summary>
    public float[] BlameByStep() => Enumerable.Range(1, Steps).Select(s => Deltas.AsSpan(s * NeuronCount, NeuronCount).ToArray().Sum(MathF.Abs)).ToArray();

    public Recurrent Clone()
    {
        var copy = new Recurrent(Steps, Others, Weights.Clone(), MemoryWeights.Clone(), Biases.Clone());
        Inputs.CopyTo(copy.Inputs, 0);
        States.CopyTo(copy.States, 0);
        Deltas.CopyTo(copy.Deltas, 0);
        Outputs.CopyTo(copy.Outputs, 0);
        return copy;
    }
}
