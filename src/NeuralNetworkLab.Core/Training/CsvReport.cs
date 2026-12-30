using NeuralNetworkLab.Datasets;

namespace NeuralNetworkLab.Training;

/// <summary>One row of the file and what the network made of it. Answers are amounts, or places in the list of groups.</summary>
/// <param name="Miss">How far off it was, to put the worst first.</param>
public sealed record CsvAnswer(int Row, float Right, float Said, float Miss);

/// <summary>How a network does on a CSV file, in the file's own terms.</summary>
/// <param name="OnTest">Whether these are rows it never trained on.</param>
/// <param name="Right">The share of rows it got right (groups).</param>
/// <param name="TypicalError">How far off it is on average, in the answer's own units (amounts).</param>
/// <param name="Guessing">The same score for not learning at all: always giving the commonest group, or the average amount.</param>
/// <param name="Mistakes">How often each group (first) was taken for each other one (second).</param>
public sealed record CsvReport(CsvProblem Problem, bool OnTest, IReadOnlyList<CsvAnswer> Answers, double? Right, double? TypicalError, double Guessing, string GuessedGroup, int[,] Mistakes)
{
    public IEnumerable<CsvAnswer> Worst => Answers.Where(a => Problem.Answer is not null || a.Said != a.Right).OrderByDescending(a => a.Miss);

    public static CsvReport? Make(TrainingSnapshot now, ExperimentSpec spec, Dataset data)
    {
        if (spec.CsvProblem is not { } problem)
        {
            return null;
        }

        var onTest = data.Test.Count > 0;
        var (samples, rows) = onTest ? (data.Test, problem.TestRows) : (data.Train, problem.TrainRows);
        var network = now.Network.Clone();
        var answers = new CsvAnswer[samples.Count];
        for (var i = 0; i < answers.Length; i++)
        {
            var output = network.Forward(samples[i].Inputs);
            var right = problem.RightAnswer(rows[i]);
            if (problem.Answer is not null)
            {
                var said = problem.Unscale(output[0]);
                answers[i] = new CsvAnswer(rows[i], right, said, float.IsNaN(said) ? float.MaxValue : MathF.Abs(said - right));
            }
            else
            {
                var said = output.Length == 1 ? output[0] >= 0.5f ? 1 : 0 : Dataset.Largest(output);
                var sure = output.Length > 1 ? output[(int)right] : right == 1 ? output[0] : 1 - output[0];
                answers[i] = new CsvAnswer(rows[i], right, said, float.IsNaN(sure) ? float.MaxValue : 1 - sure);
            }
        }

        if (problem.Answer is { } scaling)
        {
            return new CsvReport(problem, onTest, answers, null, answers.Average(a => (double)a.Miss), answers.Average(a => Math.Abs((double)a.Right - scaling.Average)), "", new int[0, 0]);
        }

        var mistakes = new int[problem.Groups.Count, problem.Groups.Count];
        foreach (var answer in answers)
        {
            mistakes[(int)answer.Right, (int)answer.Said]++;
        }

        // the commonest in training: that's all a guesser would have to go on
        var commonest = problem.TrainRows.GroupBy(problem.RightAnswer).OrderByDescending(g => g.Count()).ThenBy(g => g.Key).First().Key;
        return new CsvReport(problem, onTest, answers, answers.Average(a => a.Said == a.Right ? 1.0 : 0), null,
            answers.Average(a => a.Right == commonest ? 1.0 : 0), problem.Groups[(int)commonest], mistakes);
    }
}
