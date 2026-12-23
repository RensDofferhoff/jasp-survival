import QtQuick
import JASP.Module

Description
{
	name:			"jaspSurvivalNeo"
	title:			qsTr("Survival (NEO)")
	description:	qsTr("Perform survival, lifetime, and recurrent-event analyses.")
	version:		"0.1.0"
	author:			"JASP Team"
	maintainer:		"JASP Team <info@jasp-stats.org>"
	website:		"jasp-stats.org"
	license:		"GPL (>= 2)"
	icon:			"survival-analysis.svg"
	hasWrappers:	false

	GroupTitle
	{
		title:	qsTr("Classical")
		icon:	"survival-analysis.svg"
	}

	Analysis
	{
		menu:			qsTr("Non-Parametric")
		title:			qsTr("Non-Parametric Survival Analysis")
		func:			"NonParametricSurvivalAnalysis"
	}

	Analysis
	{
		menu:			qsTr("Semi-Parametric")
		title:			qsTr("Semi-Parametric Survival Analysis")
		func:			"SemiParametricSurvivalAnalysis"
	}

	Analysis
	{
		menu:			qsTr("Parametric")
		title:			qsTr("Parametric Survival Analysis")
		func:			"ParametricSurvivalAnalysis"
		datasetInputs: [
			{ name: "data",           label: qsTr("Survival data"),      required: true,  allColumns: false },
			{ name: "predictionData", label: qsTr("Prediction dataset"), required: false, allColumns: true  }
		]
	}

	Analysis
	{
		menu:			qsTr("Parametric Mixture")
		title:			qsTr("Parametric Mixture Survival Analysis")
		func:			"ParametricMixtureSurvivalAnalysis"
		datasetInputs: [
			{ name: "data",           label: qsTr("Survival data"),      required: true,  allColumns: false },
			{ name: "predictionData", label: qsTr("Prediction dataset"), required: false, allColumns: true  }
		]
	}

	Analysis
	{
		menu:			qsTr("Recurrent Events")
		title:			qsTr("Recurrent Event Analysis")
		func:			"RecurrentEventAnalysis"
	}
}
