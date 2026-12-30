using NeuralNetworkLab.Initialisers;
using NeuralNetworkLab.Networks;

namespace NeuralNetworkLab.Language;

/// <summary>The size of a <see cref="TinyGpt"/>.</summary>
/// <param name="ContextLength">How many tokens it can look back over.</param>
/// <param name="Width">How many numbers describe each token (the embedding size).</param>
/// <param name="Heads">Attention heads per block. Must divide <paramref name="Width"/>.</param>
/// <param name="Blocks">How many transformer blocks are stacked.</param>
public sealed record GptShape(int ContextLength = 64, int Width = 48, int Heads = 4, int Blocks = 2);

/// <summary>What a pass gives back.</summary>
/// <param name="Scores">A row per position: a score for every token that could come next.</param>
/// <param name="Attention">Per block, per head: how much each position took from each earlier one.</param>
/// <param name="Leaves">The parameters as used in this pass, holding its gradients, in <see cref="TinyGpt.Parameters"/> order.</param>
public sealed record GptPass(Matrix Scores, IReadOnlyList<float[][,]> Attention, IReadOnlyList<Matrix> Leaves);

/// <summary>
/// A very small GPT: the same kind of model as those behind ChatGPT, with tens of thousands of parameters instead of
/// billions. Given some text it scores every token for how likely it is to come next, and that is all it ever does.
/// </summary>
public sealed class TinyGpt
{
    private const int PerBlock = 12;
    private const int BeforeBlocks = 2;

    private TinyGpt(GptShape shape, int vocabulary, IReadOnlyList<Parameter> parameters)
    {
        Shape = shape;
        Vocabulary = vocabulary;
        Parameters = parameters;
    }

    public GptShape Shape { get; }

    /// <summary>How many different tokens there are.</summary>
    public int Vocabulary { get; }

    public IReadOnlyList<Parameter> Parameters { get; }
    public int ParameterCount => Parameters.Sum(p => p.Count);

    public static TinyGpt Create(GptShape shape, int vocabulary, int seed)
    {
        if (shape.Width % shape.Heads != 0)
        {
            throw new ArgumentException($"{shape.Width} doesn't divide evenly between {shape.Heads} heads.");
        }

        var random = new Random(seed);
        var width = shape.Width;
        var parameters = new List<Parameter>
        {
            Randomised("token embeddings", vocabulary, width, 0.08f),
            Randomised("position embeddings", shape.ContextLength, width, 0.08f)
        };
        for (var b = 1; b <= shape.Blocks; b++)
        {
            // the order Block() reads them in
            parameters.Add(Constant($"block {b} attention norm scale", 1));
            parameters.Add(Constant($"block {b} attention norm shift", 0));
            parameters.Add(Randomised($"block {b} queries", width, width, Fan(width)));
            parameters.Add(Randomised($"block {b} keys", width, width, Fan(width)));
            parameters.Add(Randomised($"block {b} values", width, width, Fan(width)));
            parameters.Add(Randomised($"block {b} attention output", width, width, Fan(width) / MathF.Sqrt(2 * shape.Blocks)));
            parameters.Add(Constant($"block {b} feed-forward norm scale", 1));
            parameters.Add(Constant($"block {b} feed-forward norm shift", 0));
            parameters.Add(Randomised($"block {b} feed-forward in", width, 4 * width, Fan(width)));
            parameters.Add(new Parameter($"block {b} feed-forward bias", 1, 4 * width));
            parameters.Add(Randomised($"block {b} feed-forward out", 4 * width, width, Fan(4 * width) / MathF.Sqrt(2 * shape.Blocks)));
            parameters.Add(new Parameter($"block {b} feed-forward out bias", 1, width));
        }

        parameters.Add(Constant("final norm scale", 1));
        parameters.Add(Constant("final norm shift", 0));
        parameters.Add(Randomised("next-token scores", width, vocabulary, 0.02f));
        return new TinyGpt(shape, vocabulary, parameters);

        static float Fan(int inputs) => 1 / MathF.Sqrt(inputs);

        Parameter Randomised(string name, int rows, int columns, float spread)
        {
            var p = new Parameter(name, rows, columns);
            for (var i = 0; i < p.Count; i++)
            {
                p.Values[i] = spread * Initialiser.Gaussian(random);
            }

            return p;
        }

        Parameter Constant(string name, float value)
        {
            var p = new Parameter(name, 1, width);
            Array.Fill(p.Values, value);
            return p;
        }
    }

    /// <summary>Scores for what follows each token of <paramref name="tokens"/>.</summary>
    public GptPass Forward(ReadOnlySpan<int> tokens)
    {
        if (tokens.Length == 0 || tokens.Length > Shape.ContextLength)
        {
            throw new ArgumentException($"Give it between 1 and {Shape.ContextLength} tokens.", nameof(tokens));
        }

        var leaves = Parameters.Select(Matrix.From).ToArray();
        var attention = new List<float[][,]>();

        // each token becomes a vector: what it is, plus where it is
        var signal = leaves[0].PickRows(tokens) + leaves[1].PickRows(Enumerable.Range(0, tokens.Length).ToArray());
        for (var b = 0; b < Shape.Blocks; b++)
        {
            signal = Block(signal, leaves.AsSpan(BeforeBlocks + b * PerBlock, PerBlock), attention);
        }

        var last = leaves.AsSpan(BeforeBlocks + Shape.Blocks * PerBlock);
        return new GptPass(signal.Normalise(last[0], last[1]).Times(last[2]), attention, leaves);
    }

    /// <summary>
    /// A transformer block. Attention lets positions share what they know; the feed-forward layers let each one think
    /// about it. Both add to the signal rather than replace it, which keeps gradients flowing through many blocks.
    /// </summary>
    private Matrix Block(Matrix signal, Span<Matrix> p, List<float[][,]> attention)
    {
        var normal = signal.Normalise(p[0], p[1]);
        var attended = Matrix.Attention(normal.Times(p[2]), normal.Times(p[3]), normal.Times(p[4]), Shape.Heads, out var weights);
        attention.Add(weights);
        signal += attended.Times(p[5]);

        var thought = signal.Normalise(p[6], p[7]).Times(p[8]).AddRow(p[9]).Relu().Times(p[10]).AddRow(p[11]);
        return signal + thought;
    }

    /// <summary>The scores for the token after <paramref name="tokens"/> (only the most recent ones that fit are used).</summary>
    public float[] NextScores(IReadOnlyList<int> tokens)
    {
        var recent = tokens.Skip(Math.Max(0, tokens.Count - Shape.ContextLength)).ToArray();
        var scores = Forward(recent).Scores;
        return scores.Row(scores.Rows - 1).ToArray();
    }

    public TinyGpt Clone() => new(Shape, Vocabulary, Parameters.Select(p => p.Clone()).ToArray());
}
