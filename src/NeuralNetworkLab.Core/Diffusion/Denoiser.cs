using NeuralNetworkLab.Activations;
using NeuralNetworkLab.Datasets;
using NeuralNetworkLab.Initialisers;
using NeuralNetworkLab.Networks;

namespace NeuralNetworkLab.Diffusion;

/// <summary>Part of the way from noise to a picture. Pixels go from 0 to 1, though noise can go outside that.</summary>
/// <param name="Level">How much noise there is, from <see cref="Denoiser.Levels"/> down to 0.</param>
/// <param name="Picture">What there is so far.</param>
/// <param name="Guess">What the network thought the finished picture was when it was given the one before, or null at the start.</param>
public sealed record DrawingStep(int Level, float[] Picture, float[]? Guess);

/// <summary>
/// Draws digits by taking noise away, which is how image generators work (a diffusion model). An ordinary network learns one
/// thing: given a picture with noise on it, say what it looks like underneath. To draw, it's given nothing but noise, and
/// moves a little way towards its own guess, again and again.
/// </summary>
public static class Denoiser
{
    /// <summary>From 0, a clean picture, to this, where next to nothing of it is left.</summary>
    public const int Levels = 50;

    private const int LevelInputs = 8;
    private const int Digits = 10;

    public static DenseNetwork Create(int neurons, int seed) =>
        DenseNetwork.Create(DigitsDataset.Pixels + LevelInputs + Digits, [new LayerSpec(neurons, ActivationKind.ReLU), new LayerSpec(neurons, ActivationKind.ReLU)],
            DigitsDataset.Pixels, ActivationKind.Linear, InitialiserKind.He, seed);

    /// <summary>
    /// The share of a noisy picture's strength that is still picture, from 1 down to nearly 0. It falls along a cosine, which
    /// spends more time on the middling amounts of noise, where there's most to learn (Nichol and Dhariwal, 2021).
    /// </summary>
    public static float Left(int level)
    {
        var wave = Math.Cos((level / (double)Levels + 0.008) / 1.008 * Math.PI / 2);
        return level == 0 ? 1 : (float)Math.Clamp(wave * wave, 0.0005, 0.9999);
    }

    public static float[] Noise(Random random) => [.. Enumerable.Range(0, DigitsDataset.Pixels).Select(_ => Initialiser.Gaussian(random))];

    /// <summary>A picture with noise mixed in.</summary>
    /// <param name="clean">Pixels from −1 to 1, so they're centred on 0 as the noise is.</param>
    public static float[] Mix(ReadOnlySpan<float> clean, ReadOnlySpan<float> noise, int level)
    {
        var (picture, rest) = (MathF.Sqrt(Left(level)), MathF.Sqrt(1 - Left(level)));
        var mixed = new float[clean.Length];
        for (var i = 0; i < mixed.Length; i++)
        {
            mixed[i] = picture * clean[i] + rest * noise[i];
        }

        return mixed;
    }

    /// <summary>What the network is given: the noisy pixels, how much noise there is, and which digit it's meant to be.</summary>
    public static float[] Inputs(ReadOnlySpan<float> noisy, int level, int digit)
    {
        var inputs = new float[DigitsDataset.Pixels + LevelInputs + Digits];
        noisy.CopyTo(inputs);
        for (var i = 0; i < LevelInputs / 2; i++)
        {
            // a single number is hard for a network to be precise about. Waves of different lengths make levels easy to tell apart
            var angle = MathF.PI * level / Levels * (1 << i) / 2;
            (inputs[DigitsDataset.Pixels + 2 * i], inputs[DigitsDataset.Pixels + 2 * i + 1]) = MathF.SinCos(angle);
        }

        inputs[DigitsDataset.Pixels + LevelInputs + digit] = 1;
        return inputs;
    }

    /// <summary>Its guess at the clean picture, with pixels from −1 to 1.</summary>
    public static float[] Guess(DenseNetwork network, ReadOnlySpan<float> noisy, int level, int digit) =>
        [.. network.Forward(Inputs(noisy, level, digit)).Select(v => Math.Clamp(v, -1, 1))];

    /// <summary>Draws a digit, starting from noise.</summary>
    /// <param name="network">It's used for the working, so give it a copy of one that's learning.</param>
    /// <param name="digit">Which to draw.</param>
    /// <param name="seed">Picks the noise. The same noise, digit and network always give the same drawing.</param>
    /// <param name="steps">How many goes it has at it, up to <see cref="Levels"/>.</param>
    public static IReadOnlyList<DrawingStep> Draw(DenseNetwork network, int digit, int seed, int steps = Levels)
    {
        var random = new Random(seed);
        var now = Noise(random);
        var all = new List<DrawingStep> { new(Levels, Pixels(now), null) };
        for (var step = steps; step > 0; step--)
        {
            var (level, next) = (Levels * step / steps, Levels * (step - 1) / steps);
            var guess = Guess(network, now, level, digit);
            var (left, leftNext) = (Left(level), Left(next));
            var removed = 1 - left / leftNext;
            // some of its guess, some of what was there, and a little new noise, except at the end (Ho, Jain and Abbeel, 2020)
            var towards = MathF.Sqrt(leftNext) * removed / (1 - left);
            var keep = MathF.Sqrt(left / leftNext) * (1 - leftNext) / (1 - left);
            var fresh = MathF.Sqrt(removed * (1 - leftNext) / (1 - left));
            var picture = new float[now.Length];
            for (var i = 0; i < picture.Length; i++)
            {
                picture[i] = towards * guess[i] + keep * now[i] + (next == 0 ? 0 : fresh * Initialiser.Gaussian(random));
            }

            now = picture;
            all.Add(new DrawingStep(next, Pixels(now), Pixels(guess)));
        }

        return all;
    }

    /// <summary>The real digit most like a drawing, of those it learnt from: to see whether it's only copying.</summary>
    public static Sample Closest(float[] picture) => DigitsDataset.Load().Train.MinBy(s => Distance(s.Inputs, picture))!;

    /// <summary>How far apart two pictures are: 0 if they're the same.</summary>
    public static double Distance(float[] a, float[] b)
    {
        double sum = 0;
        for (var i = 0; i < a.Length; i++)
        {
            sum += (a[i] - b[i]) * (a[i] - b[i]);
        }

        return Math.Sqrt(sum);
    }

    /// <summary>From −1 to 1, as the network has them, to 0 to 1.</summary>
    public static float[] Pixels(float[] values) => [.. values.Select(v => (v + 1) / 2)];
}
