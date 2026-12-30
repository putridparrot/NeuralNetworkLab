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
public sealed record SeriesData(string Name, string Text, string? When, string Value, int Back = SeriesData.UsualBack, bool Changes = true, int? RowsInFile = null)
{
    public const int MaxBack = CsvData.MaxInputs;
    public const int UsualBack = 12;
    public const int MinValues = 20;

    /// <summary>The fewest examples to learn from: looking a long way back leaves fewer.</summary>
    private const int MinExamples = 10;

    private static readonly string[] LikelyValues = ["value", "close", "sales", "total", "amount", "count", "price", "y"];
    private static readonly string[] LikelyTimes = ["year", "month", "week", "day", "hour", "date", "time", "period", "t"];

    private static readonly ConditionalWeakTable<string, CsvTable> Tables = [];

    private static readonly Lazy<SeriesData> CarbonDioxide = new(() =>
    {
        using var stream = typeof(SeriesData).Assembly.GetManifestResourceStream("NeuralNetworkLab.co2.csv")
            ?? throw new InvalidOperationException("The carbon dioxide file is missing from the build.");
        using var reader = new StreamReader(stream);
        return new SeriesData("co2.csv", reader.ReadToEnd(), "month", "co2");
    });

    /// <summary>Monthly carbon dioxide at Mauna Loa since 1974 (see Datasets/CarbonDioxide/SOURCE.md), to use until there's a file.</summary>
    public static SeriesData Example => CarbonDioxide.Value;

    [JsonIgnore]
    public CsvTable Table => Tables.GetValue(Text, t => CsvTable.Parse(t, series: true));

    [JsonIgnore]
    public CsvColumn ValueColumn => Table.Column(Value)!;

    [JsonIgnore]
    public SeriesTimes? Times => SeriesTimes.In(Table).FirstOrDefault(t => t.Column.Name == When);

    /// <summary>The columns that could be forecast.</summary>
    [JsonIgnore]
    public IReadOnlyList<CsvColumn> Values => Usable(Table, Times);

    /// <summary>How far back it can look and still have enough examples.</summary>
    [JsonIgnore]
    public int FurthestBack => Math.Clamp(Furthest(ValueColumn, InOrder(Table, Times).ToArray()), 1, MaxBack);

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

    /// <summary>The rows that can be put in order, earliest first.</summary>
    internal static IEnumerable<int> InOrder(CsvTable table, SeriesTimes? times) => times is null
        ? Enumerable.Range(0, table.Rows.Count)
        : Enumerable.Range(0, table.Rows.Count).Where(r => times.Order[r] is not null).OrderBy(r => times.Order[r]);

    /// <summary>Looks back no further than there are values for.</summary>
    public SeriesData Fitted() => Math.Clamp(Back, 1, FurthestBack) is var back && back == Back ? this : this with { Back = back };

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
        return table.Columns.Where(c => c.Kind == CsvKind.Number && c.Name != times?.Column.Name && c.Numbers.Count(n => n is not null) >= MinValues && Furthest(c, order) >= 1).ToArray();
    }

    /// <summary>
    /// The most earlier values that still leaves enough examples, or 0. Each needs its values in an unbroken run, with one
    /// more in case it's the changes between them.
    /// </summary>
    private static int Furthest(CsvColumn column, int[] order)
    {
        var runs = new List<int> { 0 };
        foreach (var row in order)
        {
            if (column.Numbers[row] is null)
            {
                runs.Add(0);
            }
            else
            {
                runs[^1]++;
            }
        }

        var back = MaxBack;
        while (back > 0 && runs.Sum(r => Math.Max(0, r - back - 1)) < MinExamples)
        {
            back--;
        }

        return back;
    }

    // a number that keeps rising may be the very thing to forecast, so it takes the right name to be taken for a time
    private static SeriesTimes? UsualWhen(CsvTable table) => SeriesTimes.In(table)
        .FirstOrDefault(t => t.AreDates || (table.Columns.Count > 1 && (t.Column.CountsRows || LikelyTimes.Contains(t.Column.Name, StringComparer.OrdinalIgnoreCase))));
}
