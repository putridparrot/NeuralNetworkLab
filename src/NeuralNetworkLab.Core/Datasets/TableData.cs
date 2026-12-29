namespace NeuralNetworkLab.Datasets;

/// <summary>Examples typed in by hand: any number of inputs and outputs, a row per example (its inputs, then its outputs).</summary>
public sealed record TableData(IReadOnlyList<string> InputNames, IReadOnlyList<string> OutputNames, IReadOnlyList<IReadOnlyList<float>> Rows)
{
    public const int MaxColumns = 8;
    public const int MaxRows = 64;

    /// <summary>A 1-bit adder: three inputs, two outputs. Small, and not solvable without a hidden layer.</summary>
    public static readonly TableData Default = new(["A", "B", "Carry in"], ["Sum", "Carry out"],
    [
        [0, 0, 0, 0, 0], [0, 0, 1, 1, 0], [0, 1, 0, 1, 0], [0, 1, 1, 0, 1],
        [1, 0, 0, 1, 0], [1, 0, 1, 0, 1], [1, 1, 0, 0, 1], [1, 1, 1, 1, 1]
    ]);

    public int ColumnCount => InputNames.Count + OutputNames.Count;

    /// <summary>Whether every answer is 0 or 1, so they can be marked right or wrong.</summary>
    public bool IsYesNo => Rows.All(r => r.Skip(InputNames.Count).All(v => v is 0 or 1));

    public bool IsValid => InputNames.Count is >= 1 and <= MaxColumns && OutputNames.Count is >= 1 and <= MaxColumns
        && Rows.Count is >= 1 and <= MaxRows && Rows.All(r => r.Count == ColumnCount && r.All(float.IsFinite));

    public TableData WithCell(int row, int column, float value) =>
        this with { Rows = Rows.Select((r, i) => i == row ? r.Select((v, c) => c == column ? value : v).ToArray() : r).ToArray() };

    public TableData WithRow() => Rows.Count >= MaxRows ? this : this with { Rows = [.. Rows, new float[ColumnCount]] };

    public TableData WithoutRow(int row) => Rows.Count <= 1 ? this : this with { Rows = Rows.Where((_, i) => i != row).ToArray() };

    public TableData WithInputs(int count)
    {
        count = Math.Clamp(count, 1, MaxColumns);
        var old = InputNames.Count;
        return new TableData(Resize(InputNames, count, "In"), OutputNames,
            Rows.Select(r => (IReadOnlyList<float>)[.. Pad(r.Take(old), count), .. r.Skip(old)]).ToArray());
    }

    public TableData WithOutputs(int count)
    {
        count = Math.Clamp(count, 1, MaxColumns);
        var inputs = InputNames.Count;
        return new TableData(InputNames, Resize(OutputNames, count, "Out"),
            Rows.Select(r => (IReadOnlyList<float>)[.. r.Take(inputs), .. Pad(r.Skip(inputs), count)]).ToArray());
    }

    private static IEnumerable<float> Pad(IEnumerable<float> values, int count) => values.Concat(Enumerable.Repeat(0f, count)).Take(count);

    private static string[] Resize(IReadOnlyList<string> names, int count, string prefix) =>
        Enumerable.Range(0, count).Select(i => i < names.Count ? names[i] : $"{prefix} {i + 1}").ToArray();
}
