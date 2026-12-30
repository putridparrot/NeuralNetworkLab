namespace NeuralNetworkLab.Datasets;

/// <summary>Another column that helps with a forecast.</summary>
/// <param name="Known">
/// Whether its value is known before the one being forecast, as a price or the day of the week is. The network is then given
/// it for that very time. Otherwise it's given only what came before, because anything else would be cheating.
/// </param>
public sealed record SeriesOther(string Column, bool Known);

/// <summary>Another column as inputs to the network: which rows it looks at, and how their values are scaled.</summary>
public sealed class SeriesInput
{
    private readonly float[] _values; // a number, or a word's place in the groups; NaN where it's missing

    internal SeriesInput(SeriesData data, SeriesOther other, IReadOnlyList<int> rows)
    {
        Other = other;
        Column = data.Table.Column(other.Column)!;
        Changes = data.Changes;
        _values = Read(data.Table, Column, rows);
        var steps = other.Known ? 1 : data.OthersBack;
        var latest = other.Known ? 0 : 1;
        // a change is between two values, so it takes one more
        Offsets = Enumerable.Range(0, steps + (Changes ? 1 : 0)).Select(i => latest + steps - (Changes ? 0 : 1) - i).ToArray();
        Steps = steps;
        // two words need only one input: it's either the second or it isn't
        Words = Column.Kind != CsvKind.Words ? [null] : Column.Groups.Count == 2 ? [Column.Groups[1]] : [.. Column.Groups];
    }

    public SeriesOther Other { get; }
    public CsvColumn Column { get; }
    public bool Changes { get; }

    /// <summary>Which values it takes, by how many places before the one being forecast they are. Earliest first; 0 is the same time.</summary>
    public IReadOnlyList<int> Offsets { get; }

    /// <summary>How many times each word (or the number) is given.</summary>
    public int Steps { get; }

    /// <summary>The words that each get an input, or a single null for a number.</summary>
    public IReadOnlyList<string?> Words { get; }

    public int Count => Steps * Words.Count;

    /// <summary>What's taken off each number (or change), and what it's then divided by. Words are 1 or 0, and aren't scaled.</summary>
    public float Average { get; private set; }

    public float Spread { get; private set; } = 1;

    /// <summary>The smallest and largest value it learns from.</summary>
    public float Min { get; private set; }

    public float Max { get; private set; }

    /// <summary>The value at a place in the series, or NaN if it's missing or not in the file.</summary>
    public float At(int place) => place >= 0 && place < _values.Length ? _values[place] : float.NaN;

    /// <summary>The values it takes for a forecast of <paramref name="place"/>.</summary>
    public IEnumerable<float> Given(int place) => Offsets.Select(o => At(place - o));

    /// <summary>Works out the scaling from what it learns from, up to and including a place.</summary>
    internal void Fit(int last)
    {
        var seen = _values.Take(last + 1).Where(float.IsFinite).DefaultIfEmpty(0).ToArray();
        (Min, Max) = (seen.Min(), seen.Max());
        if (Column.Kind == CsvKind.Words)
        {
            return;
        }

        var scaled = (Changes ? Enumerable.Range(1, last).Select(i => _values[i] - _values[i - 1]) : _values.Take(last + 1))
            .Where(float.IsFinite).Select(v => (double)v).DefaultIfEmpty(0).ToArray();
        var average = scaled.Average();
        var spread = Math.Sqrt(scaled.Average(v => (v - average) * (v - average)));
        (Average, Spread) = ((float)average, (float)spread > 0 ? (float)spread : 1);
    }

    /// <summary>The inputs made from <see cref="Given"/>: each step in turn, earliest first, with an input for each word.</summary>
    internal IEnumerable<float> Encode(IReadOnlyList<float> given)
    {
        for (var step = 0; step < Steps; step++)
        {
            foreach (var word in Words)
            {
                var value = Changes ? Level(given[step + 1], word) - Level(given[step], word) : Level(given[step], word);
                yield return (value - Average) / Spread;
            }
        }
    }

    /// <summary>How many places before the one being forecast a step is.</summary>
    public int Offset(int step) => Offsets[step + (Changes ? 1 : 0)];

    internal IEnumerable<string> Names() => Enumerable.Range(0, Steps).SelectMany(s => Words.Select(w => When(Offset(s), w is null ? Column.Name : $"{Column.Name}: {w}")));

    /// <summary>"price next" is for the time being forecast, and "price back 1" for the one before it.</summary>
    internal static string When(int offset, string name) => offset == 0 ? $"{name} next" : $"{name} back {offset}";

    private float Level(float value, string? word) => word is null ? value : float.IsNaN(value) ? 0 : Column.Groups[(int)value] == word ? 1 : 0;

    internal static float[] Read(CsvTable table, CsvColumn column, IReadOnlyList<int> rows)
    {
        if (column.Kind == CsvKind.Number)
        {
            return rows.Select(r => (float?)column.Numbers[r] ?? float.NaN).ToArray();
        }

        var places = column.Groups.Select((g, i) => (g, i)).ToDictionary(g => g.g, g => (float)g.i);
        return rows.Select(r => column.Group(table.Rows[r], r) is { } word ? places[word] : float.NaN).ToArray();
    }
}
