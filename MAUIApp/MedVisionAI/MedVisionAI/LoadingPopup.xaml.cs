using CommunityToolkit.Maui.Views;

namespace MedVisionAI
{
    public partial class LoadingPopup : Popup
    {
        public LoadingPopup(string message = "")
        {
            InitializeComponent();

            if (!string.IsNullOrEmpty(message))
                MessageLabel.Text = message;
        }

        public void UpdateMessage(string message)
        {
            MessageLabel.Text = message;
        }
    }
}
