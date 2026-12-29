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

            var target = new float[10];
            target[int.Parse(numbers[Pixels])] = 1;
            samples.Add(new Sample(pixels, target));
        }

        return [.. samples];
    }
}
