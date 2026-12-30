using System.Runtime.CompilerServices;
using System.Text.Json.Serialization;

namespace NeuralNetworkLab.Datasets;

/// <summary>A CSV file of something measured over and over, and how to forecast it. Saved with the experiment.</summary>
/// <param name="Text">What was in it. At most <see cref="CsvTable.MaxRows"/> rows.</param>
/// <param name="When">The column that puts the rows in order, or null if they're in order already.</param>
/// <param name="Value">The column to forecast.</param>
/// <param name="Back">How many earlier values the network is given.</param>
/// <param name="Changes">Whether it's given how much the value changed each time, and forecasts the next change, rather than the value itself.</param>
/// <param name="RowsInFile">How many rows the file had, if only some of them were kept.</param>
/// <param name="Others">Other columns that help, if any.</param>
/// <param name="OthersBack">How many earlier values it's given of each of those that isn't known beforehand.</param>
public sealed record SeriesData(string Name, string Text, string? When, string Value, int Back = SeriesData.UsualBack, bool Changes = true, int? RowsInFile = null,
    IReadOnlyList<SeriesOther>? Others = null, int OthersBack = 1)
{
    public const int MaxBack = CsvData.MaxInputs;
    public const int UsualBack = 12;
    public const int MinValues = 20;

    /// <summary>The fewest examples to learn from: looking a long way back leaves fewer.</summary>
    private const int MinExamples = 10;

    private static readonly string[] LikelyValues = ["value", "close", "sales", "total", "amount", "count", "price", "y"];
    private static readonly string[] LikelyTimes = ["year", "month", "week", "day", "hour", "date", "time", "period", "t"];

    private static readonly ConditionalWeakTable<string, CsvTable> Tables = [];

    private static readonly Lazy<SeriesData> CarbonDioxide = new(() => new SeriesData("co2.csv", Resource("co2.csv"), "month", "co2"));

    private static readonly Lazy<SeriesData> BikeHire = new(() => new SeriesData("bikes.csv", Resource("bikes.csv"), "date", "rentals", 7,
        Others: [new("temp", true), new("humidity", true), new("wind", true), new("weather", true), new("holiday", true)]));

    /// <summary>Monthly carbon dioxide at Mauna Loa since 1974 (see Datasets/CarbonDioxide/SOURCE.md), to use until there's a file.</summary>
    public static SeriesData Example => CarbonDioxide.Value;

    /// <summary>Bikes hired each day in Washington, D.C. (see Datasets/Bikes/SOURCE.md), an example with other columns to learn from.</summary>
    public static SeriesData Bikes => BikeHire.Value;

    [JsonIgnore]
    public CsvTable Table => Tables.GetValue(Text, t => CsvTable.Parse(t, series: true));

    [JsonIgnore]
    public CsvColumn ValueColumn => Table.Column(Value)!;

    [JsonIgnore]
    public SeriesTimes? Times => SeriesTimes.In(Table).FirstOrDefault(t => t.Column.Name == When);

    /// <summary>The columns that could be forecast.</summary>
    [JsonIgnore]
    public IReadOnlyList<CsvColumn> Values => Usable(Table, Times);

    /// <summary>The columns that could help with the forecast.</summary>
    [JsonIgnore]
    public IReadOnlyList<CsvColumn> OtherColumns => Table.Columns.Where(c => c.Kind != CsvKind.Unusable && c.Name != Value && c.Name != When && !c.CountsRows).ToArray();

    /// <summary>How many inputs the other columns make.</summary>
    [JsonIgnore]
    public int OtherInputs => Others?.Sum(o => CsvData.Width(Table.Column(o.Column)!) * (o.Known ? 1 : OthersBack)) ?? 0;

    [JsonIgnore]
    public int InputCount => Back + OtherInputs;

    /// <summary>How far back it can look and still have enough examples, and room for the other columns.</summary>
    [JsonIgnore]
    public int FurthestBack => Math.Clamp(Math.Min(MaxBack - OtherInputs, Furthest(back => this with { Back = back })), 1, MaxBack);

    /// <summary>The same for the other columns.</summary>
    [JsonIgnore]
    public int FurthestOthersBack => Math.Clamp(Furthest(back => this with { OthersBack = back }), 1, MaxBack);

    /// <summary>Reads a file and makes a first guess at which column is which.</summary>
    /// <exception cref="CsvException">It can't be used.</exception>
    public static SeriesData Read(string name, string text)
    {
        var table = CsvTable.Parse(text, series: true);
        int? rows = table.BadRows > 0 || table.Rows.Count > CsvTable.MaxRows ? table.RowsInFile : null;
        var when = UsualWhen(table);
        if (table.Rows.Count > CsvTable.MaxRows)
        {
            // the latest: a random few, as for other files, would leave gaps
            text = table.Write(InOrder(table, when).TakeLast(CsvTable.MaxRows).Order());
            table = CsvTable.Parse(text, series: true);
        }

        var values = Usable(table, SeriesTimes.In(table).FirstOrDefault(t => t.Column.Name == when?.Column.Name));
        if (values.Length == 0)
        {
            throw new CsvException($"It needs a column with at least {MinValues} numbers in it to forecast, without too many gaps between them.");
        }

        var value = values.FirstOrDefault(c => LikelyValues.Contains(c.Name, StringComparer.OrdinalIgnoreCase)) ?? values.FirstOrDefault(c => !c.CountsRows) ?? values[0];
        return new SeriesData(name, text, when?.Column.Name, value.Name, RowsInFile: rows).Fitted();
    }

    private static string Resource(string name)
    {
        using var stream = typeof(SeriesData).Assembly.GetManifestResourceStream($"NeuralNetworkLab.{name}")
            ?? throw new InvalidOperationException($"{name} is missing from the build.");
        using var reader = new StreamReader(stream);
        return reader.ReadToEnd();
    }

    /// <summary>The rows that can be put in order, earliest first.</summary>
    internal static IEnumerable<int> InOrder(CsvTable table, SeriesTimes? times) => times is null
        ? Enumerable.Range(0, table.Rows.Count)
        : Enumerable.Range(0, table.Rows.Count).Where(r => times.Order[r] is not null).OrderBy(r => times.Order[r]);

    /// <summary>Uses only other columns that are there, and looks back no further than there are values for.</summary>
    public SeriesData Fitted()
    {
        var data = this;
        if (Others is not null)
        {
            var there = OtherColumns.Select(c => c.Name).ToHashSet();
            var others = Others.Where(o => o is not null && there.Contains(o.Column)).DistinctBy(o => o.Column).ToArray();
            if (others.Length == 0)
            {
                data = data with { Others = null, OthersBack = 1 };
            }
            else
            {
                data = others.Length == Others.Count ? data : data with { Others = others };
                data = Math.Clamp(OthersBack, 1, MaxBack) is var most && most == OthersBack ? data : data with { OthersBack = most };
                if (data.FurthestOthersBack is var furthest && furthest < data.OthersBack)
                {
                    data = data with { OthersBack = furthest };
                }

                while (data.Others is { Count: > 0 } left && !data.Works)
                {
                    data = data with { Others = left.Count == 1 ? null : left.Take(left.Count - 1).ToArray() };
                }
            }
        }

        return Math.Clamp(data.Back, 1, data.FurthestBack) is var back && back == data.Back ? data : data with { Back = back };
    }

    /// <summary>Whether another column can be used, or used differently: there may be too many inputs, or too many gaps in it.</summary>
    public bool CanUse(SeriesOther other) => With(other).Works;

    /// <summary>Uses another column. It may have to look back less far to make room.</summary>
    public SeriesData Use(SeriesOther other) => With(other).Fitted();

    public SeriesData Without(string column) => (this with { Others = Others?.Where(o => o.Column != column).ToArray() }).Fitted();

    // in the order of the file, whichever was chosen first
    private SeriesData With(SeriesOther other) => this with
    {
        Others = (Others ?? []).Where(o => o.Column != other.Column).Append(other).OrderBy(o => Table.Column(o.Column)!.Index).ToArray()
    };

    /// <summary>Whether there's room for the other columns, and enough examples with all of them, looking back at least one.</summary>
    private bool Works => OtherInputs < MaxBack && Examples(this with { Back = 1 }) >= MinExamples;

    /// <summary>Puts the rows in order by another column, or leaves them as they are in the file.</summary>
    public SeriesData WithWhen(string? when)
    {
        var data = this with { When = when };
        return data.Values.Any(c => c.Name == Value) ? data.Fitted() : data.Values.Count > 0 ? (data with { Value = data.Values[0].Name }).Fitted() : this;
    }

    /// <summary>The same data if it can be used, a mended copy if the columns don't fit it, or null if it can't be read.</summary>
    internal SeriesData? Mended()
    {
        try
        {
            var fits = Name is not null && Table.Rows.Count <= CsvTable.MaxRows && (When is null || Times is not null) && Values.Any(c => c.Name == Value);
            return fits ? Fitted() : Read(Name ?? "data.csv", Text) with { Changes = Changes };
        }
        catch (Exception e) when (e is CsvException or ArgumentNullException)
        {
            return null;
        }
    }

    private static CsvColumn[] Usable(CsvTable table, SeriesTimes? times)
    {
        var order = InOrder(table, times).ToArray();
        return table.Columns.Where(c => c.Kind == CsvKind.Number && c.Name != times?.Column.Name && c.Numbers.Count(n => n is not null) >= MinValues && Runs(SeriesInput.Read(table, c, order)).Count(r => r > 2) >= MinExamples).ToArray();
    }

    /// <summary>The most earlier values that still leaves enough examples, or 0.</summary>
    private int Furthest(Func<int, SeriesData> looking)
    {
        var most = MaxBack;
        while (most > 0 && (looking(most).Others is not null && looking(most).OtherInputs >= MaxBack || Examples(looking(most)) < MinExamples))
        {
            most--;
        }

        return most;
    }

    /// <summary>
    /// How many examples there would be. Each needs its values in an unbroken run, with one more in case it's the changes
    /// between them, and the other columns' values too.
    /// </summary>
    private static int Examples(SeriesData data)
    {
        var rows = InOrder(data.Table, data.Times).ToArray();
        var runs = Runs(SeriesInput.Read(data.Table, data.ValueColumn, rows));
        var others = (data.Others ?? []).Select(o => (Runs: Runs(SeriesInput.Read(data.Table, data.Table.Column(o.Column)!, rows)), Latest: o.Known ? 0 : 1, Needed: o.Known ? 2 : data.OthersBack + 1)).ToArray();
        return Enumerable.Range(1, Math.Max(0, rows.Length - 1)).Count(p => runs[p] > data.Back + 1 && others.All(o => o.Runs[p - o.Latest] >= o.Needed));
    }

    /// <summary>How many values in a row there are up to each place, itself included.</summary>
    private static int[] Runs(float[] values)
    {
        var runs = new int[values.Length];
        for (var i = 0; i < values.Length; i++)
        {
            runs[i] = float.IsNaN(values[i]) ? 0 : i == 0 ? 1 : runs[i - 1] + 1;
        }

        return runs;
    }

    // a number that keeps rising may be the very thing to forecast, so it takes the right name to be taken for a time
    private static SeriesTimes? UsualWhen(CsvTable table) => SeriesTimes.In(table)
        .FirstOrDefault(t => t.AreDates || (table.Columns.Count > 1 && (t.Column.CountsRows || LikelyTimes.Contains(t.Column.Name, StringComparer.OrdinalIgnoreCase))));
}
