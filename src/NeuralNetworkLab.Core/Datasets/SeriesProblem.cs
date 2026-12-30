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
    private readonly int[] _rows;
    private readonly Func<int, string>? _after;

    private SeriesProblem(SeriesData data, float testShare)
    {
        Data = data;
        var (table, column, times) = (data.Table, data.ValueColumn, data.Times);
        _rows = SeriesData.InOrder(table, times).ToArray();
        RowsWithoutTime = table.Rows.Count - _rows.Length;
        SharedTimes = times is null ? 0 : _rows.Zip(_rows.Skip(1)).Count(p => times.Order[p.First] == times.Order[p.Second]);
        while (_rows.Length > 0 && column.Numbers[_rows[^1]] is null)
        {
            _rows = _rows[..^1]; // months still to come, perhaps
        }

        _values = _rows.Select(r => (float?)column.Numbers[r] ?? float.NaN).ToArray();
        _after = SeriesTimes.After(times is null ? Enumerable.Range(1, _rows.Length).Select(i => (double)i).ToArray() : _rows.Select(r => times.Order[r]!.Value).ToArray(), times?.AreDates == true);

        var places = Enumerable.Range(Needed, Math.Max(0, _values.Length - Needed)).Where(i => IsKnown(i - Needed, i + 1)).ToArray();
        var test = Math.Min((int)(places.Length * testShare), places.Length - 1);
        (TrainPlaces, TestPlaces) = (places[..^test], places[^test..]);

        // only from what it learns from, as with any other test
        var seen = Enumerable.Range(data.Changes ? 1 : 0, Math.Max(0, TrainPlaces[^1] + 1 - (data.Changes ? 1 : 0)))
            .Select(i => (double)(data.Changes ? _values[i] - _values[i - 1] : _values[i])).Where(double.IsFinite).ToArray();
        var average = seen.Average();
        var spread = Math.Sqrt(seen.Average(v => (v - average) * (v - average)));
        (Average, Spread, Min, Max) = ((float)average, (float)spread > 0 ? (float)spread : 1, (float)seen.Min(), (float)seen.Max());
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

    public Dataset Build() => new(Samples(TrainPlaces), Samples(TestPlaces), Enumerable.Range(0, Data.Back).Select(i => $"Back {Data.Back - i}").ToArray(),
        [Data.Value], ProblemView.Series, false, false);

    /// <summary>When a value was, as the file has it, or for ones after the end, as it would be.</summary>
    public string TimeOf(int place) => place < _rows.Length
        ? Data.Times is { } times ? Data.Table.Rows[_rows[place]][times.Column.Index] : $"row {_rows[place] + 1:N0}"
        : _after is null ? $"{place - _rows.Length + 1} ahead" : Data.Times is null ? $"row {_after(place - _rows.Length + 1)}" : _after(place - _rows.Length + 1);

    /// <summary>The network's inputs, from the <see cref="Needed"/> values before the one to forecast.</summary>
    public float[] Encode(ReadOnlySpan<float> before)
    {
        var inputs = new float[Data.Back];
        for (var i = 0; i < inputs.Length; i++)
        {
            inputs[i] = ((Data.Changes ? before[i + 1] - before[i] : before[i]) - Average) / Spread;
        }

        return inputs;
    }

    /// <summary>The network's answer as a value.</summary>
    public float Decode(float output, float latest) => output * Spread + Average + (Data.Changes ? latest : 0);

    /// <summary>What the network says the value at a place would be, from the real ones before it.</summary>
    public float Forecast(DenseNetwork network, int place)
    {
        var before = _values.AsSpan(place - Needed, Needed);
        return Decode(network.Forward(Encode(before))[0], before[^1]);
    }

    /// <summary>What comes after the end. Each forecast becomes an input to the next, so mistakes add up.</summary>
    public IReadOnlyList<float> Ahead(DenseNetwork network, int count)
    {
        if (Latest is not { } latest)
        {
            return [];
        }

        var values = latest.ToList();
        for (var i = 0; i < count; i++)
        {
            var next = Decode(network.Forward(Encode(values.TakeLast(Needed).ToArray()))[0], values[^1]);
            if (!float.IsFinite(next))
            {
                break;
            }

            values.Add(next);
        }

        return values.Skip(Needed).ToArray();
    }

    /// <summary>How far off it would be, on average, to say again the value from so many places back, or to add the change from then.</summary>
    public double RepeatMiss(int back, bool change, IReadOnlyList<int> places) =>
        places.Average(p => (double)MathF.Abs(_values[p] - (change ? _values[p - 1] + _values[p - back] - _values[p - back - 1] : _values[p - back])));

    private Sample[] Samples(IReadOnlyList<int> places) => places.Select(p =>
        new Sample(Encode(_values.AsSpan(p - Needed, Needed)), [(_values[p] - (Data.Changes ? _values[p - 1] : 0) - Average) / Spread])).ToArray();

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
