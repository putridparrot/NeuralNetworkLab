namespace NeuralNetworkLab.Language;

/// <summary>A text to train on.</summary>
/// <param name="IsChat">Whether it's made of "You:" and "Bot:" lines, so the model can be talked to.</param>
public sealed record TrainingText(string Id, string Name, string Description, bool IsChat)
{
    public string Text { get; } = Read(Id);

    private static string Read(string id)
    {
        using var stream = typeof(TrainingText).Assembly.GetManifestResourceStream($"NeuralNetworkLab.Texts.{id}.txt")
            ?? throw new InvalidOperationException($"The text {id} is missing from the build.");
        using var reader = new StreamReader(stream);
        return reader.ReadToEnd().ReplaceLineEndings("\n");
    }
}

public static class TrainingTexts
{
    public const string ChatUser = "You: ";
    public const string ChatBot = "Bot:";

    public static readonly IReadOnlyList<TrainingText> All =
    [
        new("chat", "Small talk", "Short questions and answers, so you can chat to it afterwards.", true),
        new("rhymes", "Nursery rhymes", "Traditional rhymes: short lines with strong patterns.", false),
        new("alice", "Alice in Wonderland", "The opening, by Lewis Carroll (1865). Harder: long sentences, little repetition.", false)
    ];
}
