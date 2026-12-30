using System.Collections.Concurrent;
using System.Runtime.CompilerServices;
using NeuralNetworkLab.Networks;

namespace NeuralNetworkLab.Datasets;

/// <summary>
/// A series turned into examples: a few values in a row, and the one that came next. The network learns from the earlier
/// ones and is tested on the later ones, because that's how a forecast is used. Picked at random, as rows of other files
/// are, some tests would fall between two values it had already seen.
/// </summary>
public sealed class SeriesProblem
{
    private static readonly ConditionalWeakTable<SeriesData, ConcurrentDictionary<float, SeriesProblem>> Made = [];

    private readonly float[] _values; // NaN where one is missing
    private readonly int[] _rows; // the ones after the last value too: they may say what's known ahead
    private readonly Func<int, string>? _after;

    private SeriesProblem(SeriesData data, float testShare)
    {
        Data = data;
        var (table, column, times) = (data.Table, data.ValueColumn, data.Times);
        _rows = SeriesData.InOrder(table, times).ToArray();
        RowsWithoutTime = table.Rows.Count - _rows.Length;
        SharedTimes = times is null ? 0 : _rows.Zip(_rows.Skip(1)).Count(p => times.Order[p.First] == times.Order[p.Second]);
        var known = _rows[..(Array.FindLastIndex(_rows, r => column.Numbers[r] is not null) + 1)];
        _values = SeriesInput.Read(table, column, known);
        Others = (data.Others ?? []).Select(o => new SeriesInput(data, o, _rows)).ToArray();
        _after = SeriesTimes.After(times is null ? Enumerable.Range(1, known.Length).Select(i => (double)i).ToArray() : known.Select(r => times.Order[r]!.Value).ToArray(), times?.AreDates == true);

        var places = Enumerable.Range(Needed, Math.Max(0, _values.Length - Needed)).Where(i => IsKnown(i - Needed, i + 1) && Others.All(o => o.Given(i).All(float.IsFinite))).ToArray();
        var test = Math.Min((int)(places.Length * testShare), places.Length - 1);
        (TrainPlaces, TestPlaces) = (places[..^test], places[^test..]);

        // only from what it learns from, as with any other test
        var seen = Enumerable.Range(data.Changes ? 1 : 0, Math.Max(0, TrainPlaces[^1] + 1 - (data.Changes ? 1 : 0)))
            .Select(i => (double)(data.Changes ? _values[i] - _values[i - 1] : _values[i])).Where(double.IsFinite).ToArray();
        var average = seen.Average();
        var spread = Math.Sqrt(seen.Average(v => (v - average) * (v - average)));
        (Average, Spread, Min, Max) = ((float)average, (float)spread > 0 ? (float)spread : 1, (float)seen.Min(), (float)seen.Max());
        foreach (var other in Others)
        {
            other.Fit(TrainPlaces[^1]);
        }

        (Repeat, RepeatsChange) = Enumerable.Range(1, Needed).Select(back => (Back: back, Change: false)).Concat(Enumerable.Range(1, Needed - 1).Select(back => (Back: back, Change: true)))
            .MinBy(r => RepeatMiss(r.Back, r.Change, TrainPlaces));
    }

    public SeriesData Data { get; }

    /// <summary>Where in the series each answer is, in the same order as the examples.</summary>
    public IReadOnlyList<int> TrainPlaces { get; }

    public IReadOnlyList<int> TestPlaces { get; }
    public int RowsWithoutTime { get; }

    /// <summary>Rows with the same time as another, which usually means several things are mixed together.</summary>
    public int SharedTimes { get; }

    /// <summary>What's taken off each value (or change), and what it's then divided by.</summary>
    public float Average { get; }

    public float Spread { get; }

    /// <summary>The smallest and largest value (or change) it learns from.</summary>
    public float Min { get; }

    public float Max { get; }

    /// <summary>The simplest forecast that works: which earlier value to say again. 1 is the latest; 12 may be this month last year.</summary>
    public int Repeat { get; }

    /// <summary>Whether it is the change from back then that is repeated, added to the latest value, rather than the value.</summary>
    public bool RepeatsChange { get; }

    /// <summary>The other columns that help, in the order of the file.</summary>
    public IReadOnlyList<SeriesInput> Others { get; }

    /// <summary>The values in order. NaN where one is missing.</summary>
    public IReadOnlyList<float> Values => _values;

    /// <summary>How many earlier values an answer takes. A change is between two, so changes take one more.</summary>
    public int Needed => Data.Back + (Data.Changes ? 1 : 0);

    /// <summary>The latest values, to forecast the next one from, or null if some are missing.</summary>
    public float[]? Latest => IsKnown(_values.Length - Needed, _values.Length) ? _values[^Needed..] : null;

    public static SeriesProblem For(SeriesData data, float testShare)
    {
        var made = Made.GetValue(data, _ => new());
        if (made.Count > 8)
        {
            made.Clear(); // someone is dragging the slider
        }

        return made.GetOrAdd(testShare, _ => new SeriesProblem(data, testShare));
    }

    public Dataset Build() => new(Samples(TrainPlaces), Samples(TestPlaces), [.. Enumerable.Range(0, Data.Back).Select(i => $"Back {Data.Back - i}"), .. Others.SelectMany(o => o.Names())],
        [Data.Value], ProblemView.Series, false, false);

    /// <summary>When a value was, as the file has it, or for ones after the end, as it would be.</summary>
    public string TimeOf(int place) => place < _rows.Length
        ? Data.Times is { } times ? Data.Table.Rows[_rows[place]][times.Column.Index] : $"row {_rows[place] + 1:N0}"
        : _after is null ? $"{place - _values.Length + 1} ahead" : Data.Times is null ? $"row {_after(place - _values.Length + 1)}" : _after(place - _values.Length + 1);

    /// <summary>
    /// What the network is told for a forecast: the <see cref="Needed"/> values before it, earliest first, then what each of the
    /// other columns gives. NaN where one isn't known.
    /// </summary>
    public float[] Given(int place) => Given(place, _values);

    private float[] Given(int place, IReadOnlyList<float> values) =>
        [.. Enumerable.Range(place - Needed, Needed).Select(p => p >= 0 && p < values.Count ? values[p] : float.NaN), .. Others.SelectMany(o => o.Given(place))];

    /// <summary>The network's inputs, from what it's told.</summary>
    public float[] Encode(IReadOnlyList<float> given)
    {
        var inputs = new List<float>(Data.InputCount);
        for (var i = 0; i < Data.Back; i++)
        {
            inputs.Add(((Data.Changes ? given[i + 1] - given[i] : given[i]) - Average) / Spread);
        }

        var from = Needed;
        foreach (var other in Others)
        {
            inputs.AddRange(other.Encode(given.Skip(from).Take(other.Offsets.Count).ToArray()));
            from += other.Offsets.Count;
        }

        return [.. inputs];
    }

    /// <summary>The network's answer as a value.</summary>
    public float Decode(float output, IReadOnlyList<float> given) => output * Spread + Average + (Data.Changes ? given[Needed - 1] : 0);

    /// <summary>What the network says the value at a place would be, from the real ones before it.</summary>
    public float Forecast(DenseNetwork network, int place) => Answer(network, Given(place));

    private float Answer(DenseNetwork network, float[] given) => Decode(network.Forward(Encode(given))[0], given);

    /// <summary>
    /// What comes after the end. Each forecast becomes an input to the next, so mistakes add up. It stops where the other
    /// columns do: making up values for those as well would be guessing on top of guessing.
    /// </summary>
    public IReadOnlyList<float> Ahead(DenseNetwork network, int count)
    {
        var values = _values.ToList();
        for (var i = 0; i < count; i++)
        {
            var given = Given(values.Count, values);
            if (given.Any(float.IsNaN) || Answer(network, given) is var next && !float.IsFinite(next))
            {
                break;
            }

            values.Add(next);
        }

        return values.Skip(_values.Length).ToArray();
    }

    /// <summary>The other columns whose values run out before a forecast so many places after the end.</summary>
    public IReadOnlyList<SeriesInput> RunOut(int ahead) => Others.Where(o => o.Given(_values.Length + ahead - 1).Any(float.IsNaN)).ToArray();

    /// <summary>How far off it would be, on average, to say again the value from so many places back, or to add the change from then.</summary>
    public double RepeatMiss(int back, bool change, IReadOnlyList<int> places) =>
        places.Average(p => (double)MathF.Abs(_values[p] - (change ? _values[p - 1] + _values[p - back] - _values[p - back - 1] : _values[p - back])));

    private Sample[] Samples(IReadOnlyList<int> places) => places.Select(p =>
        new Sample(Encode(Given(p)), [(_values[p] - (Data.Changes ? _values[p - 1] : 0) - Average) / Spread])).ToArray();

    private bool IsKnown(int from, int to) => from >= 0 && !HasGap(from, to);

    private bool HasGap(int from, int to)
    {
        foreach (var value in _values.AsSpan(from..to))
        {
            if (float.IsNaN(value))
            {
                return true;
            }
        }

        return false;
    }
}
