using System.Text.Json;
using System.Text.Json.Serialization;
using NeuralNetworkLab.Datasets;

namespace NeuralNetworkLab.Services;

/// <summary>A drawing the user has said is a certain digit.</summary>
/// <param name="Strokes">The lines, each a list of x, y, x, y… as shares of the pad. Kept rather than the pixels, in case how those are made changes.</param>
public sealed record OwnDigit(int Digit, float[][] Strokes)
{
    private Sample? _example;

    /// <summary>What the network learns from.</summary>
    [JsonIgnore]
    public Sample Example => _example ??= DigitsDataset.Example(
        DigitDrawing.ToImage(Strokes.Select(s => (IReadOnlyList<(float, float)>)s.Chunk(2).Select(p => (p[0], p[1])).ToArray()).ToArray()), Digit);

    internal bool IsValid => Digit is >= 0 and <= 9 && Strokes is { Length: > 0 } && Strokes.All(s => s is { Length: > 0 } && s.Length % 2 == 0 && s.All(float.IsFinite));
}

/// <summary>The user's own drawings for the Digits page to learn from, kept in a file on this computer.</summary>
public sealed class OwnDigits
{
    /// <summary>How often each comes up in an epoch. Three drawings, seen ten times each, are enough to teach it a new kind of 5.</summary>
    public const int Times = 10;

    /// <summary>With more than this, they'd start to outweigh the real data.</summary>
    public const int Most = 200;

    private readonly string? _file;

    /// <param name="file">Where to keep them, or null not to.</param>
    public OwnDigits(string? file = null)
    {
        _file = file;
        try
        {
            All = file is not null && File.Exists(file) ? (JsonSerializer.Deserialize<OwnDigit?[]>(File.ReadAllText(file)) ?? []).OfType<OwnDigit>().Where(d => d.IsValid).Take(Most).ToArray() : [];
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or JsonException)
        {
            All = [];
            // it may be someone's work, so it's put aside rather than written over
            Error = PutAside(file!) ? "Your saved drawings couldn't be read. They've been put aside in the same folder, with .bad on the end of the name." : "Your saved drawings couldn't be read.";
        }
    }

    /// <summary>A new list each time it changes.</summary>
    public IReadOnlyList<OwnDigit> All { get; private set; }

    /// <summary>What went wrong with the file, if anything did.</summary>
    public string? Error { get; private set; }

    public IReadOnlyList<Sample> Examples => All.Select(d => d.Example).ToArray();

    public event Action? Changed;

    /// <summary>Adds a drawing, or gives back null when there are already as many as there can be.</summary>
    /// <param name="instead">The same drawing, added as the wrong digit, for this to replace.</param>
    public OwnDigit? Add(int digit, IReadOnlyList<IReadOnlyList<(float X, float Y)>> strokes, OwnDigit? instead = null)
    {
        var others = All.Where(d => !ReferenceEquals(d, instead)).ToArray();
        if (others.Length >= Most)
        {
            return null;
        }

        var added = new OwnDigit(digit, strokes.Select(s => s.SelectMany(p => new[] { MathF.Round(p.X, 3), MathF.Round(p.Y, 3) }).ToArray()).ToArray());
        Set([.. others, added]);
        return added;
    }

    public void Remove(OwnDigit digit) => Set(All.Where(d => !ReferenceEquals(d, digit)).ToArray());

    public void Clear() => Set([]);

    private void Set(IReadOnlyList<OwnDigit> all)
    {
        All = all;
        Error = null;
        try
        {
            if (_file is not null)
            {
                Directory.CreateDirectory(Path.GetDirectoryName(_file)!);
                File.WriteAllText(_file, JsonSerializer.Serialize(all));
            }
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            Error = $"Your drawings couldn't be saved, so they'll be lost when the app closes: {e.Message}";
        }

        Changed?.Invoke();
    }

    private static bool PutAside(string file)
    {
        try
        {
            File.Move(file, file + ".bad", overwrite: true);
            return true;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return false;
        }
    }
}
