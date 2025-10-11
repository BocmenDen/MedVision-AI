using System.Collections.Generic;
using System.Collections.ObjectModel;

namespace MedVisionAI.Models
{
    public class SeriesGroup : ObservableCollection<Series>
    {
        public string Date { get; private set; }

        public SeriesGroup(string date, List<Series> series) : base(series)
        {
            Date = date;
        }
    }
}
