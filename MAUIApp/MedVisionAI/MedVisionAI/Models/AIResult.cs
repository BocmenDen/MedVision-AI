namespace MedVisionAI.Models
{
    public class AIResult
    {
        public string? Error { get; init; }
        public FirstModelAI? FirstModelAI { get; init; }

        public bool IsNotError => FirstModelAI != null;
    }

    public class FirstModelAI: BaseModelAI
    {
        public required byte ClassIndex { get; init; }
        public required float Prob { get; init; }
        public required string RussianClassDescription { get; init; }
    }

    public class BaseModelAI
    {
        public required float Duration { get; init; }
    }
}
