from models.Classifier import Classifier, NormalizedClassifier
from models.ResNet import ResNet50
from models.IAUNet import IAUNet


def build_model(config, num_classes):
	# Build backbone
	print("Initializing model: {}".format(config.MODEL.NAME))
	backbones = {'iaunet': IAUNet}
	if config.MODEL.NAME in backbones:
		backbone = backbones[config.MODEL.NAME]
		model = backbone(res4_stride=config.MODEL.RES4_STRIDE,
		                 pretrained=not bool(config.MODEL.RESUME))
	else:
		raise KeyError("Invalid model: '{}'".format(config.MODEL.NAME))
	print("Model size: {:.5f}M".format(sum(p.numel() for p in model.parameters())/1000000.0))

	# Build classifier
	if config.LOSS.CLA_LOSS in ['crossentropy', 'crossentropylabelsmooth']:
		classifier = Classifier(feature_dim=config.MODEL.FEATURE_DIM, num_classes=num_classes)
	else:
		classifier = NormalizedClassifier(feature_dim=config.MODEL.FEATURE_DIM, num_classes=num_classes)

	return model, classifier    
