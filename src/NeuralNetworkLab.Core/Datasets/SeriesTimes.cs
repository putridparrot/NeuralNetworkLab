using System.Globalization;
using System.Runtime.CompilerServices;
using System.Text.RegularExpressions;

namespace NeuralNetworkLab.Datasets;

/// <summary>A column that says when each row was: dates, or numbers that only go up or only go down, such as years.</summary>
public sealed partial class SeriesTimes
{
    // each way of writing dates, tried on the whole column: 03/04 alone could be either, but 03/14 gives it away
    private static readonly string[][] Styles =
    [
        ["yyyy-M-d", "yyyy/M/d", "yyyy.M.d", "yyyy-M", "yyyy/M"],
        ["d/M/yyyy", "d-M-yyyy", "d.M.yyyy", "d/M/yy", "d-M-yy", "d.M.yy"],
        ["M/d/yyyy", "M-d-yyyy", "M/d/yy", "M-d-yy"],
        ["d MMM yyyy", "d MMMM yyyy", "d-MMM-yyyy", "d-MMM-yy", "d MMM yy", "MMM d, yyyy", "MMMM d, yyyy", "MMM d yyyy", "MMMM d yyyy"],
        ["MMM yyyy", "MMMM yyyy", "MMM-yyyy", "MMM-yy", "MMM yy", "yyyy MMM", "yyyy MMMM", "yyyy-MMM", "M/yyyy"]
    ];

    private static readonly ConditionalWeakTable<CsvTable, IReadOnlyList<SeriesTimes>> Found = [];

    private SeriesTimes(CsvColumn column, IReadOnlyList<double?> order, bool areDates)
    {
        Column = column;
        Order = order;
        AreDates = areDates;
    }

    public CsvColumn Column { get; }

    /// <summary>Something to sort each row by (days, for a date), or null where there's no telling.</summary>
    public IReadOnlyList<double?> Order { get; }

    public bool AreDates { get; }

    /// <summary>The columns that could say when each row was, dates first.</summary>
    public static IReadOnlyList<SeriesTimes> In(CsvTable table) => Found.GetValue(table, t =>
        t.Columns.Select(c => Read(t, c)).OfType<SeriesTimes>().OrderByDescending(s => s.AreDates).ToArray());

    private static SeriesTimes? Read(CsvTable table, CsvColumn column)
    {
        if (column.Kind == CsvKind.Number)
        {
            return Direction(column.Numbers) != 0 ? new SeriesTimes(column, column.Numbers, false) : null;
        }

        var cells = table.Rows.Select(r => r[column.Index]).ToArray();
        SeriesTimes? first = null;
        foreach (var style in Styles)
        {
            if (Dates(cells, style) is { } dates)
            {
                var times = new SeriesTimes(column, dates, true);
                if (Direction(dates) != 0)
                {
                    return times; // in order when read this way, so this must be the way
                }

                first ??= times;
            }
        }

        return first;
    }

    /// <summary>The cells as dates, or null if any of them isn't one.</summary>
    private static double?[]? Dates(string[] cells, string[] formats)
    {
        var dates = new double?[cells.Length];
        for (var i = 0; i < cells.Length; i++)
        {
            if (CsvTable.IsMissing(cells[i]))
            {
                continue;
            }

            var parts = WithTime().Match(cells[i]);
            var (day, clock) = parts.Success ? (parts.Groups[1].Value, parts.Groups[2].Value) : (cells[i], "");
            if (!DateTime.TryParseExact(day, formats, CultureInfo.InvariantCulture, DateTimeStyles.None, out var date))
            {
                return null;
            }

            var time = default(TimeOnly);
            if (clock.Length > 0 && !TimeOnly.TryParse(clock, CultureInfo.InvariantCulture, out time))
            {
                return null;
            }

            dates[i] = (date + time.ToTimeSpan() - DateTime.UnixEpoch).TotalDays;
        }

        return dates.Any(d => d is not null) ? dates : null;
    }

    /// <summary>1 if every value is more than the last, -1 if every one is less, or 0.</summary>
    private static int Direction(IReadOnlyList<double?> values)
    {
        var known = values.OfType<double>().ToArray();
        var up = known.Zip(known.Skip(1)).Count(p => p.Second > p.First);
        var down = known.Zip(known.Skip(1)).Count(p => p.Second < p.First);
        return known.Length < 2 ? 0 : up == known.Length - 1 ? 1 : down == known.Length - 1 ? -1 : 0;
    }

    /// <summary>What to call the times after the last one, or null if the rows don't come at a regular pace.</summary>
    public static Func<int, string>? After(IReadOnlyList<double> order, bool areDates)
    {
        if (order.Count < 3)
        {
            return null;
        }

        var last = order[^1];
        var gaps = order.Zip(order.Skip(1), (a, b) => b - a).Order().ToArray();
        var usual = gaps[gaps.Length / 2];
        // most of them, so that a missing row or two doesn't matter
        bool Mostly(Func<double, bool> fits) => gaps.Count(fits) >= 0.9 * gaps.Length;
        if (!areDates)
        {
            return usual > 0 && Mostly(g => Math.Abs(g - usual) < 1e-6) ? n => CsvTable.Format(last + n * usual) : null;
        }

        var from = DateTime.UnixEpoch.AddDays(last);
        return Mostly(g => g is >= 28 and <= 31) ? n => from.AddMonths(n).ToString("MMM yyyy", CultureInfo.InvariantCulture)
            : Mostly(g => g is >= 89 and <= 92) ? n => from.AddMonths(3 * n).ToString("MMM yyyy", CultureInfo.InvariantCulture)
            : Mostly(g => g is 365 or 366) ? n => from.AddYears(n).ToString("yyyy", CultureInfo.InvariantCulture)
            : usual >= 1 && Mostly(g => Math.Abs(g - usual) < 1e-6) ? n => from.AddDays(n * usual).ToString("d MMM yyyy", CultureInfo.InvariantCulture)
            : usual > 0 && Mostly(g => Math.Abs(g - usual) < 1e-4) ? n => from.AddDays(n * usual).ToString("d MMM yyyy HH:mm", CultureInfo.InvariantCulture)
            : null;
    }

    [GeneratedRegex(@"^(.*\d)(?:T|\s+)(\d{1,2}:\d{2}(?::\d{2}(?:\.\d{1,7})?)?(?:\s*[AaPp][Mm])?)(?:\s*(?:Z|[+-]\d{2}:?\d{2}))?$")]
    private static partial Regex WithTime();
}
