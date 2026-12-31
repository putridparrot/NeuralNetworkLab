namespace NeuralNetworkLab.Memories;

/// <summary>
/// A network that remembers patterns, as described by John Hopfield in 1982. Every neuron is joined to every other one and
/// is either on (1) or off (−1). Given part of a pattern, the neurons change one at a time until they all agree.
/// </summary>
public sealed class HopfieldNetwork
{
    private readonly float[] _weights;

    /// <summary>
    /// Learns the patterns in one go: each pair of neurons gets a stronger link for every pattern they're the same in, and
    /// a weaker one for every pattern they differ in. This is Hebb's rule.
    /// </summary>
    public HopfieldNetwork(int neurons, IEnumerable<IReadOnlyList<bool>> patterns)
    {
        Neurons = neurons;
        _weights = new float[neurons * neurons];
        foreach (var pattern in patterns)
        {
            for (var a = 0; a < neurons; a++)
            {
                for (var b = 0; b < neurons; b++)
                {
                    if (a != b) // a neuron joined to itself would only hold on to what it is
                    {
                        _weights[a * neurons + b] += (pattern[a] == pattern[b] ? 1f : -1f) / neurons;
                    }
                }
            }
        }
    }

    public int Neurons { get; }

    /// <summary>The links from one neuron to each of the others.</summary>
    public ReadOnlySpan<float> Links(int neuron) => _weights.AsSpan(neuron * Neurons, Neurons);

    /// <summary>What the other neurons tell this one to be: on if it's above 0, off if it's below.</summary>
    public float Pull(IReadOnlyList<bool> state, int neuron)
    {
        var links = Links(neuron);
        var sum = 0f;
        for (var i = 0; i < links.Length; i++)
        {
            sum += state[i] ? links[i] : -links[i];
        }

        return sum;
    }

    /// <summary>Lets one neuron follow the others. Gives back whether it changed.</summary>
    public bool Update(bool[] state, int neuron)
    {
        var pull = Pull(state, neuron);
        if (MathF.Abs(pull) < 1e-5f || pull > 0 == state[neuron]) // evenly pulled, it stays as it is
        {
            return false;
        }

        state[neuron] = !state[neuron];
        return true;
    }

    /// <summary>How much the neurons disagree with their links. A change never raises it, so they always settle.</summary>
    public double Energy(IReadOnlyList<bool> state)
    {
        double sum = 0;
        for (var n = 0; n < Neurons; n++)
        {
            sum += state[n] ? Pull(state, n) : -Pull(state, n);
        }

        return -sum / 2;
    }

    /// <summary>Whether no neuron would change.</summary>
    public bool IsSettled(IReadOnlyList<bool> state)
    {
        for (var n = 0; n < Neurons; n++)
        {
            var pull = Pull(state, n);
            if (MathF.Abs(pull) >= 1e-5f && pull > 0 != state[n])
            {
                return false;
            }
        }

        return true;
    }

    /// <summary>Goes round the neurons in a random order until none of them changes.</summary>
    public void Settle(bool[] state, Random random)
    {
        var order = Enumerable.Range(0, Neurons).ToArray();
        bool changed;
        do
        {
            random.Shuffle(order);
            changed = false;
            foreach (var neuron in order)
            {
                changed |= Update(state, neuron);
            }
        }
        while (changed);
    }
}
