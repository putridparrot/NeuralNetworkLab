using NeuralNetworkLab.Initialisers;

namespace NeuralNetworkLab.Networks;

/// <summary>
/// Small filters that slide over a square picture. A filter is a neuron that sees only 3x3 pixels at a time, and uses the
/// same nine weights everywhere, so a stroke it has learnt to spot is spotted wherever it is. Each filter makes a map of
/// where it found its pattern (through ReLU), and pooling then keeps the strongest of every 2x2 squares of the map.
/// </summary>
public sealed class Convolution
{
    /// <summary>How wide and high a filter is.</summary>
    public const int Size = 3;

    private const int Pool = 2;
    private const int Edge = Size / 2;

    private readonly float[] _deltas;
    private readonly int[] _strongest;

    public Convolution(int side, int filters)
        : this(side, new Parameter("Filter weights", filters, Size * Size), new Parameter("Filter biases", filters, 1))
    {
    }

    private Convolution(int side, Parameter weights, Parameter biases)
    {
        Side = side;
        Weights = weights;
        Biases = biases;
        Inputs = new float[side * side];
        Maps = new float[weights.Rows * side * side];
        Outputs = new float[weights.Rows * PooledSide * PooledSide];
        _deltas = new float[Maps.Length];
        _strongest = new int[Outputs.Length];
    }

    /// <summary>The picture's width and height, in pixels.</summary>
    public int Side { get; }

    /// <summary>A map's width and height after pooling.</summary>
    public int PooledSide => Side / Pool;

    public int FilterCount => Weights.Rows;

    /// <summary>One row per filter: its nine weights, from the top left.</summary>
    public Parameter Weights { get; }

    public Parameter Biases { get; }

    /// <summary>The picture from the last forward pass.</summary>
    public float[] Inputs { get; }

    /// <summary>How strongly each filter found its pattern at each pixel, one map after another.</summary>
    public float[] Maps { get; }

    /// <summary>The maps after pooling: what the next layer is given.</summary>
    public float[] Outputs { get; }

    public static Convolution Create(int side, int filters, InitialiserKind initialiser, Random random)
    {
        var made = new Convolution(side, filters);
        Initialiser.Fill(made.Weights, initialiser, random);
        return made;
    }

    public void Forward(ReadOnlySpan<float> picture)
    {
        picture.CopyTo(Inputs);
        for (var f = 0; f < FilterCount; f++)
        {
            var map = Map(Maps, f);
            map.Fill(Biases.Values[f]);
            for (var w = 0; w < Size * Size; w++)
            {
                var weight = Weights[f, w];
                foreach (var (at, from, count) in new Overlap(Side, w))
                {
                    var pixels = Inputs.AsSpan(from, count);
                    var sums = map.Slice(at, count);
                    for (var i = 0; i < pixels.Length; i++)
                    {
                        sums[i] += weight * pixels[i];
                    }
                }
            }

            foreach (ref var value in map)
            {
                value = MathF.Max(0, value); // ReLU; NaN stays NaN, so a run that blows up is noticed
            }
        }

        for (var o = 0; o < Outputs.Length; o++)
        {
            var (f, y, x) = (o / (PooledSide * PooledSide), o / PooledSide % PooledSide * Pool, o % PooledSide * Pool);
            var best = (f * Side + y) * Side + x;
            for (var i = 1; i < Pool * Pool; i++)
            {
                var other = (f * Side + y + i / Pool) * Side + x + i % Pool;
                best = Maps[other] > Maps[best] ? other : best;
            }

            _strongest[o] = best;
            Outputs[o] = Maps[best];
        }
    }

    /// <summary>
    /// Blame from the first ordinary layer. Only the strongest pixel of each square was passed on, so it takes all the
    /// blame. A weight was used at every pixel, so its gradient is the sum over all of them.
    /// </summary>
    public void Backward(Layer next)
    {
        CollectDeltas(next);
        for (var f = 0; f < FilterCount; f++)
        {
            var deltas = Map(_deltas, f);
            foreach (var delta in deltas)
            {
                Biases.Gradients[f] += delta;
            }

            for (var w = 0; w < Size * Size; w++)
            {
                var gradient = 0f;
                foreach (var (at, from, count) in new Overlap(Side, w))
                {
                    var pixels = Inputs.AsSpan(from, count);
                    var blame = deltas.Slice(at, count);
                    for (var i = 0; i < pixels.Length; i++)
                    {
                        gradient += blame[i] * pixels[i];
                    }
                }

                Weights.Gradients[f * Size * Size + w] += gradient;
            }
        }
    }

    /// <summary>How the loss changes with each pixel: the blame of every place in the maps it was part of, through the weight it met there.</summary>
    internal float[] BlameForInputs(Layer next)
    {
        CollectDeltas(next);
        var blame = new float[Inputs.Length];
        for (var f = 0; f < FilterCount; f++)
        {
            var deltas = Map(_deltas, f);
            for (var w = 0; w < Size * Size; w++)
            {
                foreach (var (at, from, count) in new Overlap(Side, w))
                {
                    for (var i = 0; i < count; i++)
                    {
                        blame[from + i] += Weights[f, w] * deltas[at + i];
                    }
                }
            }
        }

        return blame;
    }

    private void CollectDeltas(Layer next)
    {
        Array.Clear(_deltas);
        for (var o = 0; o < Outputs.Length; o++)
        {
            if (Outputs[o] > 0) // ReLU's slope is 0 otherwise
            {
                _deltas[_strongest[o]] = next.BlameFor(o);
            }
        }
    }

    public Convolution Clone()
    {
        var copy = new Convolution(Side, Weights.Clone(), Biases.Clone());
        Inputs.CopyTo(copy.Inputs, 0);
        Maps.CopyTo(copy.Maps, 0);
        Outputs.CopyTo(copy.Outputs, 0);
        _strongest.CopyTo(copy._strongest, 0);
        return copy;
    }

    private Span<float> Map(float[] values, int filter) => values.AsSpan(filter * Side * Side, Side * Side);

    /// <summary>
    /// Where one of a filter's weights lands as the filter slides over the picture, row by row. Past the edges there's
    /// nothing, which counts as 0.
    /// </summary>
    private ref struct Overlap(int side, int weight)
    {
        private readonly int _down = weight / Size - Edge, _across = weight % Size - Edge;
        private int _row = Math.Max(0, Edge - weight / Size) - 1;

        /// <summary>The row's first place in the map, the pixel the weight is over there, and how many there are.</summary>
        public readonly (int At, int From, int Count) Current
        {
            get
            {
                var first = Math.Max(0, -_across);
                return (_row * side + first, (_row + _down) * side + first + _across, side - Math.Abs(_across));
            }
        }

        public bool MoveNext() => ++_row < side - Math.Max(0, _down);
        public readonly Overlap GetEnumerator() => this;
    }
}
