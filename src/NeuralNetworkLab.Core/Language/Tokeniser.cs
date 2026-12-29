namespace NeuralNetworkLab.Language;

/// <summary>
/// Turns text into numbers and back. Here a token is one character, which keeps the list short; the big models use
/// pieces of words, but the idea is the same.
/// </summary>
public sealed class Tokeniser
{
    private readonly Dictionary<char, int> _ids;

    public Tokeniser(string text)
    {
        Characters = text.Distinct().Order().ToArray();
        _ids = Characters.Select((c, i) => (c, i)).ToDictionary(p => p.c, p => p.i);
    }

    /// <summary>Every character the model knows. A token's number is its place in this list.</summary>
    public IReadOnlyList<char> Characters { get; }

    public int Count => Characters.Count;

    /// <summary>The numbers for <paramref name="text"/>. Characters that weren't in the training text are left out.</summary>
    public int[] Encode(string text) => text.Where(_ids.ContainsKey).Select(c => _ids[c]).ToArray();

    public string Decode(IEnumerable<int> tokens) => string.Concat(tokens.Select(t => Characters[t]));

    /// <summary>A token to show on screen: spaces and line ends made visible.</summary>
    public string Show(int token) => Characters[token] switch { ' ' => "␣", '\n' => "↵", var c => c.ToString() };
}
