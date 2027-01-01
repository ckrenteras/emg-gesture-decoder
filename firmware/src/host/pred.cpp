#include <vector>
#include <cmath>
#include <ArduinoEigenDense.h>
#include "pred.h"
#include "feature_extraction.h"

static_assert(NUM_FEATURES == MODEL_NUM_FEATURES,
    "firmware feature count doesn't match the trained model. Rerun export_model_header.py or fix feature_extraction");

LdaResult predict(const VectorXd& x, const LdaModel& model) {
    double scores[MODEL_NUM_CLASSES];
    int bestI = 0;

    for (int i = 0; i < model.numClasses; ++i) {
        VectorXd diff = x - model.centroids.col(i);
        scores[i] = std::log(model.priors[i])
                  - 0.5 * (diff.transpose() * model.invCov * diff).value();
        if (scores[i] > scores[bestI]) bestI = i;
    }

    // softmax shifted by the max so the exponentials can't underflow to 0/0
    double sum = 0.0;
    for (int i = 0; i < model.numClasses; ++i) {
        sum += std::exp(scores[i] - scores[bestI]);
    }

    return { model.classLabels[bestI], 1.0 / sum };   // winner's term is exp(0) = 1
}

void loadLdaModel(LdaModel& model, const MatrixXd& centroids) {
    model.numClasses = MODEL_NUM_CLASSES;
    model.classLabels.assign(MODEL_CLASS_IDS, MODEL_CLASS_IDS + MODEL_NUM_CLASSES);
    model.priors.assign(MODEL_PRIORS, MODEL_PRIORS + MODEL_NUM_CLASSES);
    model.invCov = Map<const Matrix<double, MODEL_NUM_FEATURES, MODEL_NUM_FEATURES, RowMajor>>(
        &MODEL_INV_COV[0][0]);
    model.centroids = centroids;
}
