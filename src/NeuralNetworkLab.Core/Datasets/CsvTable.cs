using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;

namespace NeuralNetworkLab.Datasets;

/// <summary>The file can't be used, with the reason in words for the person who chose it.</summary>
public sealed class CsvException(string message) : Exception(message);

/// <summary>What a column holds.</summary>
public enum CsvKind
{
    Number,

    /// <summary>A few different words, such as male and female.</summary>
    Words,

    /// <summary>Nothing a network could use: see <see cref="CsvColumn.WhyNot"/>.</summary>
    Unusable
}

/// <param name="Numbers">Each row's value, or null where it's missing (numbers only).</param>
/// <param name="Groups">The different values, if there are few enough to be told apart as groups. Otherwise empty.</param>
/// <param name="WhyNot">Why it can't be used, if it can't.</param>
/// <param name="CountsRows">It only numbers the rows: 1, 2, 3 and so on.</param>
public sealed record CsvColumn(string Name, int Index, CsvKind Kind, IReadOnlyList<double?> Numbers, IReadOnlyList<string> Groups, string? WhyNot, bool CountsRows)
{
    /// <summary>The group a row is in, or null if the value is missing. 1 and 1.0 are the same group.</summary>
    public string? Group(string[] cells, int row) =>
        Kind == CsvKind.Number ? Numbers[row] is { } number ? CsvTable.Format(number) : null
        : CsvTable.IsMissing(cells[Index]) ? null : cells[Index];
}

/// <summary>A CSV file, read. Works out for itself what separates the values, whether there are headings and what each column holds.</summary>
public sealed partial class CsvTable
{
    public const int MaxRows = 5000;
    public const int MaxColumns = 100;
    public const int MinRows = 10;
    public const int MaxGroups = 10;

    private static readonly HashSet<string> MissingValues = new(["", "NA", "N/A", "NaN", "null", "none", "?", "-"], StringComparer.OrdinalIgnoreCase);

    private CsvTable(IReadOnlyList<CsvColumn> columns, IReadOnlyList<string[]> rows, int rowsInFile, int badRows, char separator)
    {
        Columns = columns;
        Rows = rows;
        RowsInFile = rowsInFile;
        BadRows = badRows;
        Separator = separator;
    }

    public IReadOnlyList<CsvColumn> Columns { get; }
    public IReadOnlyList<string[]> Rows { get; }

    /// <summary>How many rows there were before any were left out.</summary>
    public int RowsInFile { get; }

    /// <summary>Rows left out for having more values than there are columns, which usually means a stray separator.</summary>
    public int BadRows { get; }

    public char Separator { get; }

    public CsvColumn? Column(string? name) => Columns.FirstOrDefault(c => c.Name == name);

    public static bool IsMissing(string cell) => MissingValues.Contains(cell);

    internal static string Format(double value) => value.ToString("0.######", CultureInfo.InvariantCulture);

    /// <summary>A file's bytes as text. Excel often saves CSV in the older one-byte encoding, which isn't valid UTF-8.</summary>
    public static string Decode(byte[] bytes)
    {
        try
        {
            using var reader = new StreamReader(new MemoryStream(bytes), new UTF8Encoding(false, true), detectEncodingFromByteOrderMarks: true);
            return reader.ReadToEnd();
        }
        catch (DecoderFallbackException)
        {
            return Encoding.Latin1.GetString(bytes);
        }
    }

    /// <param name="series">Whether it is one thing measured over and over, for which one column is enough.</param>
    /// <exception cref="CsvException">There's nothing here to learn from.</exception>
    public static CsvTable Parse(string text, bool series = false)
    {
        if (text.Contains('\0'))
        {
            throw new CsvException("That isn't a text file. If it's a spreadsheet, save it as CSV first, or copy the cells and paste them.");
        }

        text = text.TrimStart('\uFEFF');
        char? given = null;
        if (SeparatorLine().Match(text) is { Success: true } line) // Excel's own way of saying what the separator is
        {
            given = line.Groups[1].Value[0];
            text = text[line.Length..];
        }

        var separator = given ?? FindSeparator(text);
        var records = Records(text, separator).ToList();
        if (records.Count == 0)
        {
            throw new CsvException("There's nothing in it.");
        }

        var width = records[0].Length;
        if (width < 2 && !series)
        {
            throw new CsvException("It has only one column. It needs one for the answer and at least one to work it out from, separated by commas, semicolons or tabs.");
        }

        if (width > MaxColumns)
        {
            throw new CsvException($"It has {width} columns, and the most that can be used is {MaxColumns}. Take out the ones you don't need.");
        }

        var hasHeadings = HasHeadings(records, separator);
        var names = Names(hasHeadings ? records[0] : new string[width]);
        var all = records.Skip(hasHeadings ? 1 : 0).ToList();
        var good = all.Where(r => r.Skip(width).All(c => c.Length == 0)).Select(r => Enumerable.Range(0, width).Select(i => i < r.Length ? r[i] : "").ToArray()).ToList();
        if (good.Count < MinRows)
        {
            throw new CsvException($"It has {good.Count} row{(good.Count == 1 ? "" : "s")} of data that can be used, and it needs at least {(series ? SeriesData.MinValues : MinRows)}.{(series ? "" : " For a handful of examples, choose the table you type in.")}");
        }

        return new CsvTable(names.Select((n, i) => Describe(n, i, good, separator)).ToArray(), good, all.Count, all.Count - good.Count, separator);
    }

    /// <summary>The same table with only some of its rows, written out again.</summary>
    internal string Write(IEnumerable<int> rows)
    {
        string Cell(string c) => c.Contains(Separator) || c.Contains('"') || c.Contains('\n') || c.Contains('\r') ? $"\"{c.Replace("\"", "\"\"")}\"" : c;
        var text = new StringBuilder();
        text.AppendJoin(Separator, Columns.Select(c => Cell(c.Name))).Append('\n');
        foreach (var row in rows)
        {
            text.AppendJoin(Separator, Rows[row].Select(Cell)).Append('\n');
        }

        return text.ToString();
    }

    private static CsvColumn Describe(string name, int index, List<string[]> rows, char separator)
    {
        CsvColumn Unusable(string why) => new(name, index, CsvKind.Unusable, [], [], why, false);
        var present = rows.Select(r => r[index]).Where(c => !IsMissing(c)).ToList();
        if (present.Count == 0)
        {
            return Unusable("empty");
        }

        var numbers = rows.Select(r => IsMissing(r[index]) ? null : Number(r[index], separator)).ToArray();
        if (numbers.Count(n => n is not null) == present.Count)
        {
            var different = numbers.OfType<double>().Distinct().Order().Take(MaxGroups + 1).ToArray();
            if (different.Length == 1)
            {
                return Unusable("the same in every row");
            }

            var counts = Enumerable.Range(1, numbers.Length - 1).All(i => numbers[i] - numbers[i - 1] == 1);
            return new CsvColumn(name, index, CsvKind.Number, numbers, different.Length <= MaxGroups ? different.Select(Format).ToArray() : [], null, counts);
        }

        var words = present.Distinct().Order(StringComparer.OrdinalIgnoreCase).ThenBy(w => w, StringComparer.Ordinal).ToArray();
        return words.Length == 1 ? Unusable("the same in every row")
            : words.Length > MaxGroups ? Unusable($"{words.Length:N0} different words: {MaxGroups} is the most")
            : new CsvColumn(name, index, CsvKind.Words, [], words, null, false);
    }

    /// <summary>A number, however it's written: 1234.5, 1,234.5 or, where commas aren't separators, 1234,5.</summary>
    internal static double? Number(string cell, char separator)
    {
        if (cell.Contains(','))
        {
            if (cell.Count(c => c == ',') == 1 && !cell.Contains('.') && (separator == ';' || (separator != ',' && !Thousands().IsMatch(cell))))
            {
                cell = cell.Replace(',', '.');
            }
            else if (Thousands().IsMatch(cell))
            {
                cell = cell.Replace(",", "");
            }
            else
            {
                return null;
            }
        }

        // as a float in the end, so it has to fit in one
        return double.TryParse(cell, NumberStyles.Float, CultureInfo.InvariantCulture, out var value) && float.IsFinite((float)value) ? value : null;
    }

    private static char FindSeparator(string text)
    {
        var best = (Separator: ',', Score: 0.0);
        foreach (var separator in new[] { ',', ';', '\t', '|' })
        {
            var widths = Records(text, separator).Take(20).Select(r => r.Length).ToArray();
            if (widths.Length > 0 && widths[0] > 1)
            {
                var score = 1000.0 * widths.Count(w => w == widths[0]) / widths.Length + widths[0]; // lines that agree, then more columns
                best = score > best.Score ? (separator, score) : best;
            }
        }

        return best.Separator;
    }

    /// <summary>The first line is headings if it has no numbers, or has a word on top of a column of numbers.</summary>
    private static bool HasHeadings(List<string[]> records, char separator)
    {
        var first = records[0];
        if (!first.Any(c => Number(c, separator) is not null))
        {
            return true;
        }

        var below = records.Skip(1).Take(50).ToList();
        return Enumerable.Range(0, first.Length).Any(i => !IsMissing(first[i]) && Number(first[i], separator) is null
            && below.Select(r => i < r.Length ? r[i] : "").Where(c => !IsMissing(c)).ToArray() is { Length: > 0 } values && values.All(v => Number(v, separator) is not null));
    }

    private static List<string> Names(string?[] headings)
    {
        var names = new List<string>();
        for (var i = 0; i < headings.Length; i++)
        {
            var name = string.IsNullOrWhiteSpace(headings[i]) ? $"Column {i + 1}" : Spaces().Replace(headings[i]!, " ");
            var unique = name;
            for (var n = 2; names.Contains(unique); n++)
            {
                unique = $"{name} ({n})";
            }

            names.Add(unique);
        }

        return names;
    }

    /// <summary>Splits text into lines of values. A value in quotes can hold separators, line breaks and doubled quotes.</summary>
    private static IEnumerable<string[]> Records(string text, char separator)
    {
        var cells = new List<string>();
        var cell = new StringBuilder();
        var quoted = false;
        for (var i = 0; i <= text.Length; i++)
        {
            var c = i < text.Length ? text[i] : '\n';
            if (quoted && i < text.Length)
            {
                if (c != '"')
                {
                    cell.Append(c);
                }
                else if (i + 1 < text.Length && text[i + 1] == '"')
                {
                    cell.Append('"');
                    i++;
                }
                else
                {
                    quoted = false;
                }
            }
            else if (c == '"' && string.IsNullOrWhiteSpace(cell.ToString()))
            {
                cell.Clear();
                quoted = true;
            }
            else if (c == separator || c is '\n' or '\r')
            {
                cells.Add(cell.ToString().Trim());
                cell.Clear();
                if (c != separator)
                {
                    if (cells.Any(v => v.Length > 0)) // not a blank line, or the second half of \r\n
                    {
                        yield return [.. cells];
                    }

                    cells.Clear();
                }
            }
            else
            {
                cell.Append(c);
            }
        }
    }

    [GeneratedRegex(@"^[-+]?\d{1,3}(,\d{3})+(\.\d+)?$")]
    private static partial Regex Thousands();

    [GeneratedRegex(@"\s+")]
    private static partial Regex Spaces();

    [GeneratedRegex(@"\A""?sep=(.)""?\r?\n")]
    private static partial Regex SeparatorLine();
}
