using System.Runtime.CompilerServices;
using System.Text.Json.Serialization;

namespace NeuralNetworkLab.Datasets;

/// <summary>A CSV file to learn from, and which of its columns to use. Saved with the experiment, so that it can be opened anywhere.</summary>
/// <param name="Name">What the file was called.</param>
/// <param name="Text">What was in it. At most <see cref="CsvTable.MaxRows"/> rows.</param>
/// <param name="Answer">The column to learn to predict.</param>
/// <param name="Inputs">The columns to predict it from.</param>
/// <param name="AsGroups">Whether an answer that is a number is really the name of a group.</param>
/// <param name="RowsInFile">How many rows the file had, if only some of them were kept.</param>
public sealed record CsvData(string Name, string Text, string Answer, IReadOnlyList<string> Inputs, bool AsGroups = false, int? RowsInFile = null)
{
    /// <summary>The most inputs the network can have, counting one for each different word.</summary>
    public const int MaxInputs = 24;

    private static readonly string[] LikelyAnswers = ["target", "label", "class", "answer", "output", "species", "y"];

    // reading takes a while, and nearly every copy of this record has the same text
    private static readonly ConditionalWeakTable<string, CsvTable> Tables = [];

    private static readonly Lazy<CsvData> Penguins = new(() =>
    {
        using var stream = typeof(CsvData).Assembly.GetManifestResourceStream("NeuralNetworkLab.penguins.csv")
            ?? throw new InvalidOperationException("The penguins file is missing from the build.");
        using var reader = new StreamReader(stream);
        return new CsvData("penguins.csv", reader.ReadToEnd(), "species", ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]);
    });

    /// <summary>344 real penguins of three species (see Datasets/Penguins/SOURCE.md), to use until there's a file.</summary>
    public static CsvData Example => Penguins.Value;

    [JsonIgnore]
    public CsvTable Table => Tables.GetValue(Text, t => CsvTable.Parse(t));

    [JsonIgnore]
    public CsvColumn AnswerColumn => Table.Column(Answer)!;

    /// <summary>The possible answers, or none when the answer is an amount.</summary>
    [JsonIgnore]
    public IReadOnlyList<string> Groups => AnswerColumn.Kind == CsvKind.Words || AsGroups ? AnswerColumn.Groups : [];

    /// <summary>How many inputs a column becomes. Two words need only one: it's either the second or it isn't.</summary>
    public static int Width(CsvColumn column) => column.Kind == CsvKind.Words && column.Groups.Count > 2 ? column.Groups.Count : 1;

    [JsonIgnore]
    public int InputCount => Inputs.Sum(i => Width(Table.Column(i)!));

    /// <summary>Whether a column could be added without there being too many inputs.</summary>
    public bool HasRoomFor(CsvColumn column) => InputCount + Width(column) <= MaxInputs;

    /// <summary>Reads a file and makes a first guess at which column is the answer.</summary>
    /// <exception cref="CsvException">It can't be used.</exception>
    public static CsvData Read(string name, string text)
    {
        var table = CsvTable.Parse(text);
        int? rows = table.BadRows > 0 || table.Rows.Count > CsvTable.MaxRows ? table.RowsInFile : null;
        if (table.Rows.Count > CsvTable.MaxRows)
        {
            // picked at random, because files are often sorted, and the first rows of those are all alike
            var picked = Enumerable.Range(0, table.Rows.Count).ToArray();
            new Random(1).Shuffle(picked);
            text = table.Write(picked.Take(CsvTable.MaxRows).Order());
            table = CsvTable.Parse(text);
        }

        var usable = table.Columns.Where(c => c.Kind != CsvKind.Unusable).ToArray();
        if (usable.Length < 2)
        {
            throw new CsvException("It needs at least two columns of numbers, or of a few different words. "
                + string.Join(" ", table.Columns.Where(c => c.WhyNot is not null).Take(3).Select(c => $"{c.Name} is {c.WhyNot}.")));
        }

        var answer = usable.LastOrDefault(c => LikelyAnswers.Contains(c.Name, StringComparer.OrdinalIgnoreCase)) ?? usable.LastOrDefault(c => !c.CountsRows) ?? usable[^1];
        return new CsvData(name, text, "", [], RowsInFile: rows).WithAnswer(answer);
    }

    /// <summary>Learns a different column, from all the others that will fit.</summary>
    public CsvData WithAnswer(CsvColumn answer)
    {
        // inputs that were picked stay as they are; otherwise the old answer becomes one, as the first guess at the answer may have been wrong
        var picked = Table.Column(Answer) is not null && !Inputs.SequenceEqual(Usual()) ? Inputs.Where(i => i != answer.Name).ToArray() : [];
        var data = this with { Answer = answer.Name, AsGroups = LooksLikeGroups(answer), Inputs = picked };
        return picked.Length > 0 ? data : data with { Inputs = data.Usual() };
    }

    /// <summary>Adds an input or takes it away. There's always at least one.</summary>
    public CsvData Toggle(CsvColumn column)
    {
        var inputs = Inputs.Contains(column.Name) ? Inputs.Where(i => i != column.Name).ToArray()
            : HasRoomFor(column) ? Table.Columns.Select(c => c.Name).Where(n => n == column.Name || Inputs.Contains(n)).ToArray() : Inputs;
        return inputs.Count == 0 ? this : this with { Inputs = inputs };
    }

    /// <summary>The same data if it can be used, a mended copy if the columns don't fit it, or null if it can't be read.</summary>
    internal CsvData? Mended()
    {
        try
        {
            var usable = Table.Columns.Where(c => c.Kind != CsvKind.Unusable && c.Name != Answer).Select(c => c.Name).ToHashSet();
            if (Name is null || Table.Rows.Count > CsvTable.MaxRows || Table.Column(Answer) is not { Kind: not CsvKind.Unusable } answer)
            {
                return Read(Name ?? "data.csv", Text);
            }

            if (Inputs is { Count: > 0 } && Inputs.All(usable.Contains) && Inputs.Distinct().Count() == Inputs.Count && InputCount <= MaxInputs && (!AsGroups || answer.Groups.Count > 0))
            {
                return this;
            }

            return this with { Inputs = Usual(), AsGroups = AsGroups && answer.Groups.Count > 0 };
        }
        catch (Exception e) when (e is CsvException or ArgumentNullException)
        {
            return null;
        }
    }

    /// <summary>Numbers for a few groups, such as 0 and 1 or a class of 1 to 3, are more likely names than amounts.</summary>
    private static bool LooksLikeGroups(CsvColumn column) =>
        column.Kind == CsvKind.Number && column.Groups.Count > 0 && column.Numbers.All(n => n is null || n == Math.Floor(n.Value));

    private string[] Usual()
    {
        var inputs = new List<string>();
        var room = MaxInputs;
        var usable = Table.Columns.Where(c => c.Kind != CsvKind.Unusable && c.Name != Answer).ToArray();
        foreach (var column in usable.Where(c => !c.CountsRows).DefaultIfEmpty(usable.FirstOrDefault()).OfType<CsvColumn>())
        {
            if (Width(column) <= room)
            {
                inputs.Add(column.Name);
                room -= Width(column);
            }
        }

        return [.. inputs];
    }
}
