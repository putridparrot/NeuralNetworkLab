using System.Numerics;
using System.Runtime.InteropServices;
using NeuralNetworkLab.Networks;

namespace NeuralNetworkLab.Language;

/// <summary>
/// A grid of numbers that remembers how it was calculated, so gradients can flow back through any mix of operations
/// ("automatic differentiation"). The dense network works its gradients out by hand; a transformer has too many kinds of
/// step for that to stay readable, so each operation here knows its own way back and <see cref="Backward"/> runs them in reverse.
/// </summary>
public sealed class Matrix
{
    private readonly Matrix[] _sources;
    private Action? _back;

    public Matrix(int rows, int columns) : this(rows, columns, new float[rows * columns], [])
    {
    }

    private Matrix(int rows, int columns, float[] values, Matrix[] sources)
    {
        Rows = rows;
        Columns = columns;
        Values = values;
        Gradients = new float[values.Length];
        _sources = sources;
    }

    public int Rows { get; }
    public int Columns { get; }
    public float[] Values { get; }
    public float[] Gradients { get; }

    public Span<float> Row(int row) => Values.AsSpan(row * Columns, Columns);
    public Span<float> GradientRow(int row) => Gradients.AsSpan(row * Columns, Columns);

    /// <summary>
    /// A parameter as the start of a calculation. It shares the parameter's values but has gradients of its own, so
    /// several examples can be worked on at once and added up afterwards.
    /// </summary>
    public static Matrix From(Parameter parameter) => new(parameter.Rows, parameter.Columns, parameter.Values, []);

    /// <summary>Works out every gradient this result (one number, the loss) depends on.</summary>
    public void Backward()
    {
        var order = new List<Matrix>();
        var seen = new HashSet<Matrix>();
        Visit(this);
        Gradients[0] = 1; // the loss changes one for one with itself
        for (var i = order.Count - 1; i >= 0; i--)
        {
            order[i]._back?.Invoke();
        }

        void Visit(Matrix m)
        {
            if (!seen.Add(m))
            {
                return;
            }

            foreach (var source in m._sources)
            {
                Visit(source);
            }

            order.Add(m); // after everything it was made from
        }
    }

    public static Matrix operator +(Matrix a, Matrix b)
    {
        Check(a.Rows == b.Rows && a.Columns == b.Columns, "Added matrices must be the same size.");
        var result = new Matrix(a.Rows, a.Columns, new float[a.Values.Length], [a, b]);
        a.Values.CopyTo(result.Values, 0);
        AddScaled(result.Values, b.Values, 1);
        result._back = () =>
        {
            AddScaled(a.Gradients, result.Gradients, 1);
            AddScaled(b.Gradients, result.Gradients, 1);
        };
        return result;
    }

    /// <summary>Adds the same row (a bias) to every row.</summary>
    public Matrix AddRow(Matrix row)
    {
        Check(row.Rows == 1 && row.Columns == Columns, "The row must be as wide as the matrix.");
        var result = new Matrix(Rows, Columns, (float[])Values.Clone(), [this, row]);
        for (var r = 0; r < Rows; r++)
        {
            AddScaled(result.Row(r), row.Values, 1);
        }

        result._back = () =>
        {
            AddScaled(Gradients, result.Gradients, 1);
            for (var r = 0; r < Rows; r++)
            {
                AddScaled(row.Gradients, result.GradientRow(r), 1);
            }
        };
        return result;
    }

    /// <summary>Matrix multiplication: every row of this against every column of <paramref name="other"/>.</summary>
    public Matrix Times(Matrix other)
    {
        Check(Columns == other.Rows, "The first matrix must be as wide as the second is tall.");
        var result = new Matrix(Rows, other.Columns, new float[Rows * other.Columns], [this, other]);
        for (var r = 0; r < Rows; r++)
        {
            for (var k = 0; k < Columns; k++)
            {
                AddScaled(result.Row(r), other.Row(k), Values[r * Columns + k]);
            }
        }

        result._back = () =>
        {
            for (var r = 0; r < Rows; r++)
            {
                for (var k = 0; k < Columns; k++)
                {
                    Gradients[r * Columns + k] += Dot(result.GradientRow(r), other.Row(k));
                    AddScaled(other.GradientRow(k), result.GradientRow(r), Values[r * Columns + k]);
                }
            }
        };
        return result;
    }

    /// <summary>Picks rows by number: how a token (or a position) becomes its vector.</summary>
    public Matrix PickRows(ReadOnlySpan<int> indices)
    {
        var picked = indices.ToArray();
        var result = new Matrix(picked.Length, Columns, new float[picked.Length * Columns], [this]);
        for (var r = 0; r < picked.Length; r++)
        {
            Row(picked[r]).CopyTo(result.Row(r));
        }

        result._back = () =>
        {
            for (var r = 0; r < picked.Length; r++)
            {
                AddScaled(GradientRow(picked[r]), result.GradientRow(r), 1);
            }
        };
        return result;
    }

    /// <summary>ReLU on every value.</summary>
    public Matrix Relu()
    {
        var result = new Matrix(Rows, Columns, new float[Values.Length], [this]);
        for (var i = 0; i < Values.Length; i++)
        {
            result.Values[i] = MathF.Max(0, Values[i]);
        }

        result._back = () =>
        {
            for (var i = 0; i < Values.Length; i++)
            {
                if (Values[i] > 0)
                {
                    Gradients[i] += result.Gradients[i];
                }
            }
        };
        return result;
    }

    /// <summary>
    /// Layer normalisation: shifts and scales each row to mean 0 and spread 1, then lets the network choose a scale and
    /// shift per column. It keeps numbers a sensible size however many layers they go through.
    /// </summary>
    public Matrix Normalise(Matrix scale, Matrix shift)
    {
        var result = new Matrix(Rows, Columns, new float[Values.Length], [this, scale, shift]);
        var normal = new float[Values.Length];
        var spreads = new float[Rows];
        for (var r = 0; r < Rows; r++)
        {
            var row = Row(r);
            float mean = 0, variance = 0;
            foreach (var v in row)
            {
                mean += v / Columns;
            }

            foreach (var v in row)
            {
                variance += (v - mean) * (v - mean) / Columns;
            }

            spreads[r] = MathF.Sqrt(variance + 1e-5f);
            for (var c = 0; c < Columns; c++)
            {
                var n = (row[c] - mean) / spreads[r];
                normal[r * Columns + c] = n;
                result.Values[r * Columns + c] = n * scale.Values[c] + shift.Values[c];
            }
        }

        result._back = () =>
        {
            for (var r = 0; r < Rows; r++)
            {
                float sum = 0, along = 0;
                for (var c = 0; c < Columns; c++)
                {
                    var i = r * Columns + c;
                    scale.Gradients[c] += result.Gradients[i] * normal[i];
                    shift.Gradients[c] += result.Gradients[i];
                    var g = result.Gradients[i] * scale.Values[c];
                    sum += g;
                    along += g * normal[i];
                }

                for (var c = 0; c < Columns; c++)
                {
                    var i = r * Columns + c;
                    Gradients[i] += (result.Gradients[i] * scale.Values[c] - sum / Columns - normal[i] * along / Columns) / spreads[r];
                }
            }
        };
        return result;
    }

    /// <summary>
    /// Attention, the heart of a transformer. Every position asks a question (its query), compares it with the keys of
    /// every earlier position and itself, and takes a blend of their values: more from the ones that match. Several heads
    /// do this side by side on their own share of the columns, so they can look for different things.
    /// </summary>
    /// <param name="queries">What each position is looking for.</param>
    /// <param name="keys">What each position offers to be found by.</param>
    /// <param name="values">What each position passes on when attended to.</param>
    /// <param name="heads">How many heads share the columns.</param>
    /// <param name="weights">For each head, how much each position (row) takes from each other one (column).</param>
    public static Matrix Attention(Matrix queries, Matrix keys, Matrix values, int heads, out float[][,] weights)
    {
        int length = queries.Rows, width = queries.Columns / heads;
        Check(queries.Columns % heads == 0, "The width must divide evenly between the heads.");
        var result = new Matrix(length, queries.Columns, new float[length * queries.Columns], [queries, keys, values]);
        var scale = 1 / MathF.Sqrt(width); // or the scores grow with the width and softmax picks one winner
        var all = weights = new float[heads][,];

        for (var h = 0; h < heads; h++)
        {
            var attention = all[h] = new float[length, length];
            var from = h * width;
            for (var t = 0; t < length; t++)
            {
                // only positions up to t: a language model mustn't see the characters it's about to guess
                Span<float> scores = new float[t + 1];
                for (var s = 0; s <= t; s++)
                {
                    scores[s] = scale * Dot(queries.Row(t).Slice(from, width), keys.Row(s).Slice(from, width));
                }

                Activations.Activation.Softmax(scores, scores);
                for (var s = 0; s <= t; s++)
                {
                    attention[t, s] = scores[s];
                    AddScaled(result.Row(t).Slice(from, width), values.Row(s).Slice(from, width), scores[s]);
                }
            }
        }

        result._back = () =>
        {
            for (var h = 0; h < heads; h++)
            {
                var attention = all[h];
                var from = h * width;
                for (var t = 0; t < length; t++)
                {
                    var gradient = result.GradientRow(t).Slice(from, width);
                    var toWeight = new float[t + 1];
                    var expected = 0f;
                    for (var s = 0; s <= t; s++)
                    {
                        AddScaled(values.GradientRow(s).Slice(from, width), gradient, attention[t, s]);
                        toWeight[s] = Dot(gradient, values.Row(s).Slice(from, width));
                        expected += toWeight[s] * attention[t, s];
                    }

                    for (var s = 0; s <= t; s++)
                    {
                        var toScore = attention[t, s] * (toWeight[s] - expected) * scale; // back through softmax
                        AddScaled(queries.GradientRow(t).Slice(from, width), keys.Row(s).Slice(from, width), toScore);
                        AddScaled(keys.GradientRow(s).Slice(from, width), queries.Row(t).Slice(from, width), toScore);
                    }
                }
            }
        };
        return result;
    }

    /// <summary>
    /// The loss for guessing the next token: each row holds a score per token, <paramref name="answers"/> the token that
    /// really came next. The average of -log(probability given to the right one).
    /// </summary>
    public Matrix CrossEntropy(ReadOnlySpan<int> answers)
    {
        Check(answers.Length == Rows, "There must be an answer for every row.");
        var right = answers.ToArray();
        var result = new Matrix(1, 1, new float[1], [this]);
        var probabilities = new float[Values.Length];
        double loss = 0;
        for (var r = 0; r < Rows; r++)
        {
            var row = probabilities.AsSpan(r * Columns, Columns);
            Activations.Activation.Softmax(Row(r), row);
            loss -= Math.Log(Math.Max(row[right[r]], 1e-9f));
        }

        result.Values[0] = (float)(loss / Rows);
        result._back = () =>
        {
            for (var r = 0; r < Rows; r++)
            {
                for (var c = 0; c < Columns; c++)
                {
                    var i = r * Columns + c;
                    Gradients[i] += result.Gradients[0] * (probabilities[i] - (c == right[r] ? 1 : 0)) / Rows;
                }
            }
        };
        return result;
    }

    /// <summary>target += source x scale, several numbers at a time where the processor can.</summary>
    internal static void AddScaled(Span<float> target, ReadOnlySpan<float> source, float scale)
    {
        var wideTarget = MemoryMarshal.Cast<float, Vector<float>>(target);
        var wideSource = MemoryMarshal.Cast<float, Vector<float>>(source);
        var wideScale = new Vector<float>(scale);
        for (var i = 0; i < wideTarget.Length; i++)
        {
            wideTarget[i] += wideSource[i] * wideScale;
        }

        for (var i = wideTarget.Length * Vector<float>.Count; i < target.Length; i++)
        {
            target[i] += source[i] * scale;
        }
    }

    private static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        var wideA = MemoryMarshal.Cast<float, Vector<float>>(a);
        var wideB = MemoryMarshal.Cast<float, Vector<float>>(b);
        var sums = Vector<float>.Zero;
        for (var i = 0; i < wideA.Length; i++)
        {
            sums += wideA[i] * wideB[i];
        }

        var total = Vector.Sum(sums);
        for (var i = wideA.Length * Vector<float>.Count; i < a.Length; i++)
        {
            total += a[i] * b[i];
        }

        return total;
    }

    private static void Check(bool ok, string message)
    {
        if (!ok)
        {
            throw new ArgumentException(message);
        }
    }
}
