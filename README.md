# Clinical AI ExampleGov

This repository contains code and notebooks for machine learning classification projects in clinical and biological domains, including diabetes and E. coli datasets. Models are implemented using PyTorch, XGBoost, and Random Forest, with support for both binary and multiclass classification.

The purpose for these outputs is to be used in a demo dashboard that compares the effectiveness of each model.



## Features

- **Modular Model Training:**  
  All model training functions are in `src/clinical_models.py` for easy reuse and testing.
- **Binary & Multiclass Support:**  
  Functions support both binary and multiclass classification.
- **Hyperparameter Tuning:**  
  Uses Bayesian search for XGBoost and grid search for Random Forest.
- **Clean Outputs:**  
  Predictions are saved to CSV files in the `output/` directory.

## License

MIT License

---

**Note:**  
This project is intended for educational and research purposes. Please ensure you have the right to use any clinical or biological data in accordance with relevant regulations and guidelines.
