using NeuralNetworkLab.Activations;
using NeuralNetworkLab.Initialisers;
using NeuralNetworkLab.Training;

namespace NeuralNetworkLab.Datasets;

/// <summary>Makes the examples an experiment trains on. The same seed always gives the same points.</summary>
public static class DatasetBuilder
{
    public static Dataset Build(ExperimentSpec spec) => Problem.Group(spec.Problem) switch
    {
        ProblemGroup.Classification => Plane(spec),
        ProblemGroup.Curve => Curve(spec),
        ProblemGroup.Gate => Gate(spec),
        ProblemGroup.Csv => spec.CsvProblem!.Build(spec.OutputCount),
        ProblemGroup.Forecast => spec.SeriesProblem!.Build(),
        _ => Table(spec)
    };

    private static Dataset Plane(ExperimentSpec spec)
    {
        var random = new Random(spec.DataSeed);
        var classes = spec.EffectiveClasses;
        var outputs = spec.OutputCount;
        var samples = new List<Sample>(spec.SampleCount);
        for (var i = 0; i < spec.SampleCount; i++)
        {
            var c = i % classes;
            var (x, y) = Point(spec.Problem, c, classes, random);
            x += spec.Noise * Initialiser.Gaussian(random);
            y += spec.Noise * Initialiser.Gaussian(random);
            samples.Add(new Sample(InputFeatures.Values(spec.Features, x, y), ClassTarget(c, outputs), (x, y)));
        }

        var (train, test) = Split(samples, spec.TestShare, random);
        var names = outputs == 1 ? ["Blue?"] : Enumerable.Range(0, outputs).Select(ClassName).ToArray();
        return new Dataset(train, test, spec.Features.Select(f => InputFeatures.Name(f)).ToArray(), names, ProblemView.Plane, true, true, -1.2f, 1.2f);
    }

    /// <summary>Class colours by name, in the order the UI draws them. A single yes/no output is "is it blue?" (class 1).</summary>
    public static string ClassName(int index) => index switch { 0 => "Orange", 1 => "Blue", 2 => "Green", _ => "Pink" };

    private static (float X, float Y) Point(ProblemKind kind, int c, int classes, Random random)
    {
        switch (kind)
        {
            case ProblemKind.Circles:
            {
                var radius = c == 1 ? 0.45f * MathF.Sqrt(random.NextSingle()) : 0.65f + 0.3f * random.NextSingle();
                return Polar(radius, random.NextSingle() * MathF.Tau);
            }
            case ProblemKind.Xor:
            {
                // class 1 where the signs differ, with a small gap along the axes
                var x = 0.06f + 0.9f * random.NextSingle();
                var y = 0.06f + 0.9f * random.NextSingle();
                var flip = random.Next(2) == 0 ? 1 : -1;
                return c == 1 ? (flip * x, -flip * y) : (flip * x, flip * y);
            }
            case ProblemKind.Blobs:
            {
                var (x, y) = Polar(0.6f, MathF.Tau * c / classes + MathF.PI / 4);
                return (x + 0.13f * Initialiser.Gaussian(random), y + 0.13f * Initialiser.Gaussian(random));
            }
            case ProblemKind.Spirals:
            {
                var t = random.NextSingle();
                return Polar(0.08f + 0.9f * t, 1.5f * MathF.Tau / 2 * t * 1.6f + MathF.Tau * c / classes);
            }
            default:
            {
                var angle = random.NextSingle() * MathF.PI;
                return c == 1
                    ? (0.6f * MathF.Cos(angle) - 0.3f, 0.7f * MathF.Sin(angle) - 0.2f)
                    : (0.3f - 0.6f * MathF.Cos(angle), 0.2f - 0.7f * MathF.Sin(angle));
            }
        }
    }

    private static (float, float) Polar(float radius, float angle) => (radius * MathF.Cos(angle), radius * MathF.Sin(angle));

    internal static float[] ClassTarget(int c, int outputs)
    {
        if (outputs == 1)
        {
            return [c];
        }

        var target = new float[outputs];
        target[c] = 1; // "one-hot": 1 for the right class, 0 for the others
        return target;
    }

    /// <summary>The true curve, without noise.</summary>
    public static float CurveValue(ProblemKind kind, float x) => kind switch
    {
        ProblemKind.Sine => 0.8f * MathF.Sin(1.5f * MathF.PI * x),
        ProblemKind.Step => x < -0.33f ? -0.6f : x < 0.33f ? 0.6f : -0.1f,
        ProblemKind.Polynomial => 2.2f * x * x * x - 1.5f * x + 0.1f,
        _ => 0.7f * x + 0.1f
    };

    private static Dataset Curve(ExperimentSpec spec)
    {
        var random = new Random(spec.DataSeed);
        var samples = new List<Sample>(spec.SampleCount);
        for (var i = 0; i < spec.SampleCount; i++)
        {
            var x = 2 * random.NextSingle() - 1;
            var y = CurveValue(spec.Problem, x) + spec.Noise * Initialiser.Gaussian(random);
            samples.Add(new Sample(InputFeatures.Values(spec.Features, x, 0), [y], (x, y)));
        }

        var (train, test) = Split(samples, spec.TestShare, random);
        return new Dataset(train, test, spec.Features.Select(f => InputFeatures.Name(f, curve: true)).ToArray(), ["y"], ProblemView.Curve, false, false);
    }

    private static Dataset Gate(ExperimentSpec spec)
    {
        var samples = new List<Sample>();
        // NOT has one input, so its two examples sit side by side across the middle of the picture
        (int A, int B)[] rows = spec.Problem == ProblemKind.GateNot ? [(0, 0), (1, 0)] : [(0, 0), (0, 1), (1, 0), (1, 1)];
        foreach (var (a, b) in rows)
        {
            var on = spec.Problem switch
            {
                ProblemKind.GateNot => a == 0,
                ProblemKind.GateAnd => (a & b) == 1,
                ProblemKind.GateOr => (a | b) == 1,
                ProblemKind.GateNand => (a & b) == 0,
                ProblemKind.GateNor => (a | b) == 0,
                ProblemKind.GateXor => (a ^ b) == 1,
                _ => a == b // XNOR
            };
            samples.Add(new Sample(InputFeatures.Values(spec.Features, a, b), ClassTarget(on ? 1 : 0, spec.OutputCount), (a, spec.Problem == ProblemKind.GateNot ? 0.5f : b)));
        }

        // these examples are all there is: nothing to hold back for testing
        return new Dataset(samples, [], spec.Features.Select(f => InputFeatures.Name(f)).ToArray(),
            spec.OutputCount == 1 ? ["Out"] : ["0", "1"], ProblemView.Plane, true, true, -0.5f, 1.5f);
    }

    private static Dataset Table(ExperimentSpec spec)
    {
        var table = spec.Table;
        var inputs = table.InputNames.Count;
        var samples = table.Rows.Select(r => new Sample(r.Take(inputs).ToArray(), r.Skip(inputs).ToArray())).ToArray();
        var oneClass = table.IsYesNo && spec.OutputActivation == ActivationKind.Softmax;
        return new Dataset(samples, [], table.InputNames, table.OutputNames, ProblemView.Table, table.IsYesNo, oneClass);
    }

    private static (IReadOnlyList<Sample> Train, IReadOnlyList<Sample> Test) Split(List<Sample> samples, float testShare, Random random)
    {
        var shuffled = samples.ToArray();
        random.Shuffle(shuffled);
        var test = (int)(shuffled.Length * testShare);
        return (shuffled[test..], shuffled[..test]);
    }
}
