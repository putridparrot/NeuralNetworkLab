using NeuralNetworkLab.Networks;

namespace NeuralNetworkLab.Datasets;

/// <summary>
/// 5,620 handwritten digits as 8x8 images (UCI "Optical Recognition of Handwritten Digits", CC BY 4.0: see
/// Datasets/Digits/SOURCE.md). The test digits were written by different people from the training ones.
/// </summary>
public static class DigitsDataset
{
    public const int Side = 8;
    public const int Pixels = Side * Side;

    private static readonly Lazy<Dataset> Loaded = new(() => new Dataset(
        Read("optdigits.tra"), Read("optdigits.tes"),
        Enumerable.Range(0, Pixels).Select(i => $"row {i / Side + 1}, column {i % Side + 1}").ToArray(),
        Enumerable.Range(0, 10).Select(i => i.ToString()).ToArray(), ProblemView.Table, true, true));

    public static Dataset Load() => Loaded.Value;

    /// <summary>A picture and the digit it is, to learn from.</summary>
    public static Sample Example(float[] pixels, int digit)
    {
        var target = new float[10];
        target[digit] = 1;
        return new Sample(pixels, target);
    }

    /// <summary>The same picture moved sideways. What goes over the edge is lost, but the outer columns are nearly always empty.</summary>
    /// <param name="across">How many pixels to the right, or to the left if it's negative.</param>
    public static float[] Moved(float[] pixels, int across)
    {
        var moved = new float[Pixels];
        for (var i = 0; i < Pixels; i++)
        {
            var x = i % Side - across;
            moved[i] = x is >= 0 and < Side ? pixels[i - across] : 0;
        }

        return moved;
    }

    /// <summary>The share of the test digits a network gets right when they're all one pixel to the left, or to the right.</summary>
    public static double RightWhenMoved(DenseNetwork network)
    {
        var data = Load();
        var copy = network.Clone();
        return new[] { -1, 1 }.Average(across => (double)data.Test.Count(s => data.IsCorrect(copy.Forward(Moved(s.Inputs, across)), s.Target)) / data.Test.Count);
    }

    private static Sample[] Read(string name)
    {
        using var stream = typeof(DigitsDataset).Assembly.GetManifestResourceStream($"NeuralNetworkLab.Digits.{name}")
            ?? throw new InvalidOperationException($"The digits file {name} is missing from the build.");
        using var reader = new StreamReader(stream);
        var samples = new List<Sample>();
        while (reader.ReadLine() is { Length: > 0 } line)
        {
            var numbers = line.Split(',');
            var pixels = new float[Pixels];
            for (var i = 0; i < Pixels; i++)
            {
                pixels[i] = int.Parse(numbers[i]) / 16f; // each is a count from 0 to 16
            }

            samples.Add(Example(pixels, int.Parse(numbers[Pixels])));
        }

        return [.. samples];
    }
}
