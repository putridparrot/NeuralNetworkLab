namespace NeuralNetworkLab.Language;

/// <summary>What a word is. The network is never told: it's for colouring the map and checking what was learnt.</summary>
public enum WordKind
{
    Animal,
    Person,
    Food,
    Drink,
    Vehicle,
    Colour,
    Action,
    Other
}

/// <summary>
/// Short sentences made up by the app, such as "the cat drinks milk". Real models learn from billions of words, but these
/// are simple enough for two numbers a word to be worth looking at.
/// </summary>
public static class WordSentences
{
    /// <summary>A word that means nothing. How it's used in the sentences is all there is to go on.</summary>
    public const string MadeUp = "wug";

    /// <summary>Stands for the places before the first word and after the last.</summary>
    public const string Nothing = "–";

    private static readonly string[] Animals = ["cat", "dog", "horse", "cow", "bird", "mouse"];
    private static readonly string[] People = ["king", "queen", "boy", "girl", "farmer", "teacher"];
    private static readonly string[] Foods = ["bread", "cake", "cheese", "rice", "soup", "fruit"];
    private static readonly string[] Drinks = ["milk", "water", "juice", "tea"];
    private static readonly string[] Vehicles = ["car", "bus", "train", "boat", "bike", "lorry"];
    private static readonly string[] Colours = ["red", "blue", "green", "yellow"];

    // {a}nimal, {p}erson, {f}ood, {d}rink, {v}ehicle, {c}olour
    private static readonly string[] Patterns =
    [
        "the {a} eats {f}", "the {a} drinks {d}", "the {a} sleeps", "the {a} chases the {a}", "the {a} bites the {p}",
        "the {p} eats {f}", "the {p} drinks {d}", "the {p} reads", "the {p} feeds the {a}", "the {p} strokes the {a}",
        "the {p} drives the {v}", "the {p} mends the {v}", "the {p} cooks {f}", "the {p} buys {f}", "the {p} pours {d}",
        "the {v} is {c}", "the {v} stops", "the {c} {v} stops", "the {p} drives the {c} {v}"
    ];

    public static IReadOnlyList<WordKind> MadeUpKinds { get; } = [WordKind.Animal, WordKind.Food, WordKind.Vehicle];

    /// <summary>Every word, in the same order whatever the made-up one is used as.</summary>
    public static IReadOnlyList<string> Words { get; } =
    [
        Nothing, .. Animals, .. People, .. Foods, .. Drinks, .. Vehicles, .. Colours,
        .. Patterns.SelectMany(p => p.Split(' ')).Where(w => w[0] != '{').Distinct(), MadeUp
    ];

    /// <summary>Whether a word is in one of the groups: an animal, a person, a food, a drink, a vehicle or a colour.</summary>
    public static bool HasGroup(string word) => Kind(word, WordKind.Animal) is not (WordKind.Action or WordKind.Other);

    /// <param name="word">One of <see cref="Words"/>.</param>
    /// <param name="madeUp">What the made-up word is used as.</param>
    public static WordKind Kind(string word, WordKind madeUp) =>
        word == MadeUp ? madeUp
        : Animals.Contains(word) ? WordKind.Animal : People.Contains(word) ? WordKind.Person : Foods.Contains(word) ? WordKind.Food
        : Drinks.Contains(word) ? WordKind.Drink : Vehicles.Contains(word) ? WordKind.Vehicle : Colours.Contains(word) ? WordKind.Colour
        : word is Nothing or "the" or "is" ? WordKind.Other : WordKind.Action;

    /// <summary>
    /// A new sentence. Words of the same kind are as likely as each other: if some went together more than others, two
    /// numbers wouldn't be enough to show that too, and the groups would come apart as it learnt.
    /// </summary>
    public static string[] Write(Random random, WordKind madeUp)
    {
        var sentence = Patterns[random.Next(Patterns.Length)].Split(' ');
        for (var i = 0; i < sentence.Length; i++)
        {
            (string[] Words, WordKind Kind)? choice = sentence[i] switch
            {
                "{a}" => (Animals, WordKind.Animal),
                "{p}" => (People, WordKind.Person),
                "{f}" => (Foods, WordKind.Food),
                "{d}" => (Drinks, WordKind.Drink),
                "{v}" => (Vehicles, WordKind.Vehicle),
                "{c}" => (Colours, WordKind.Colour),
                _ => null
            };
            if (choice is { } from)
            {
                var pick = random.Next(from.Words.Length + (from.Kind == madeUp ? 1 : 0));
                sentence[i] = pick == from.Words.Length ? MadeUp : from.Words[pick];
            }
        }

        return sentence;
    }
}
