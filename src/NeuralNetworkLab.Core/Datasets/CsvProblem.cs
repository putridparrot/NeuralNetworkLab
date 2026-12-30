using System.Collections.Concurrent;
using System.Runtime.CompilerServices;

namespace NeuralNetworkLab.Datasets;

/// <summary>One of the network's inputs, made from a column.</summary>
/// <param name="Word">The word it stands for: the input is 1 for that word and 0 for any other. Null for a number.</param>
/// <param name="Average">What is taken off a number, so that they're centred on 0.</param>
/// <param name="Spread">What it's then divided by, so that every column has the same say whatever its units.</param>
public sealed record CsvInput(CsvColumn Column, string? Word, float Average, float Spread, float Min, float Max)
{
    public string Name => Word is null ? Column.Name : $"{Column.Name}: {Word}";

    public float Scale(float value) => (value - Average) / Spread;
}

/// <summary>
/// A CSV file turned into numbers a network can learn from. The averages come from the training rows alone: the test rows
/// have to stay unseen, or the score on them would flatter the network.
/// </summary>
public sealed class CsvProblem
{
    // the same data is asked for by every run of a sweep, and each time the page is drawn
    private static readonly ConditionalWeakTable<CsvData, ConcurrentDictionary<(int, float), CsvProblem>> Made = [];

    private readonly float[][] _train;
    private readonly float[][] _test;

    private CsvProblem(CsvData data, int seed, float testShare)
    {
        Data = data;
        Groups = data.Groups;
        var table = data.Table;
        var answer = data.AnswerColumn;
        var rows = Enumerable.Range(0, table.Rows.Count).Where(r => answer.Group(table.Rows[r], r) is not null).ToArray();
        RowsWithoutAnswer = table.Rows.Count - rows.Length;
        new Random(seed).Shuffle(rows);
        var test = Math.Min((int)(rows.Length * testShare), rows.Length - 1);
        (TestRows, TrainRows) = (rows[..test], rows[test..]);

        Inputs = data.Inputs.SelectMany(i => MakeInputs(table.Column(i)!, TrainRows)).ToArray();
        Answer = Groups.Count > 0 ? null : MakeInputs(answer, TrainRows).Single();
        _train = TrainRows.Select(Encode).ToArray();
        _test = TestRows.Select(Encode).ToArray();
    }

    public CsvData Data { get; }

    /// <summary>The file's rows, in the same order as the examples made from them.</summary>
    public IReadOnlyList<int> TrainRows { get; }

    public IReadOnlyList<int> TestRows { get; }
    public int RowsWithoutAnswer { get; }
    public IReadOnlyList<CsvInput> Inputs { get; }

    /// <summary>The possible answers, or none when the answer is an amount.</summary>
    public IReadOnlyList<string> Groups { get; }

    /// <summary>How the answer was scaled, when it's an amount.</summary>
    public CsvInput? Answer { get; }

    public static CsvProblem For(CsvData data, int seed, float testShare)
    {
        var made = Made.GetValue(data, _ => new());
        if (made.Count > 8)
        {
            made.Clear(); // someone is dragging the slider
        }

        return made.GetOrAdd((seed, testShare), _ => new CsvProblem(data, seed, testShare));
    }

    /// <summary>The network's answer in the file's own units.</summary>
    public float Unscale(float output) => output * Answer!.Spread + Answer.Average;

    /// <summary>What a row's right answer is, as an amount or as a place in <see cref="Groups"/>.</summary>
    public float RightAnswer(int row) => Answer is null ? GroupOf(row) : (float)Data.AnswerColumn.Numbers[row]!.Value;

    public Dataset Build(int outputs) => new(Samples(TrainRows, _train, outputs), Samples(TestRows, _test, outputs), Inputs.Select(i => i.Name).ToArray(),
        Answer is not null ? [Answer.Name] : outputs == 1 ? [$"{Groups[1]}?"] : Groups, ProblemView.Csv, Answer is null, Answer is null);

    private Sample[] Samples(IReadOnlyList<int> rows, float[][] inputs, int outputs) => rows.Select((row, i) => new Sample(inputs[i], Target(row, outputs))).ToArray();

    private float[] Target(int row, int outputs) => Answer is not null ? [Answer.Scale(RightAnswer(row))] : DatasetBuilder.ClassTarget(GroupOf(row), outputs);

    private int GroupOf(int row)
    {
        var group = Data.AnswerColumn.Group(Data.Table.Rows[row], row);
        for (var i = 0; i < Groups.Count; i++)
        {
            if (Groups[i] == group)
            {
                return i;
            }
        }

        return -1;
    }

    /// <summary>A missing number counts as average, and a missing word as none of them.</summary>
    private float[] Encode(int row) => Inputs.Select(i => i.Word is null
        ? i.Column.Numbers[row] is { } number ? i.Scale((float)number) : 0
        : Data.Table.Rows[row][i.Column.Index] == i.Word ? 1 : 0).ToArray();

    private static IEnumerable<CsvInput> MakeInputs(CsvColumn column, IReadOnlyList<int> rows)
    {
        if (column.Kind == CsvKind.Words)
        {
            return column.Groups.Skip(column.Groups.Count == 2 ? 1 : 0).Select(word => new CsvInput(column, word, 0, 1, 0, 1));
        }

        var values = rows.Select(r => column.Numbers[r]).OfType<double>().DefaultIfEmpty(0).ToArray();
        var average = values.Average();
        var spread = Math.Sqrt(values.Average(v => (v - average) * (v - average)));
        return [new CsvInput(column, null, (float)average, (float)spread > 0 ? (float)spread : 1, (float)values.Min(), (float)values.Max())];
    }
}
