# here llm will detect risk in user query and respond accordingly


from typing import Annotated, Literal

from pydantic import BaseModel, Field


Severity = Annotated[
    Literal["Low", "Medium", "High"],
    Field(
        description="""
Risk severity:
- Low: Safe to travel with normal precautions.
- Medium: Travel is possible but requires extra caution.
- High: Serious risk. Travel should be postponed or avoided if possible.
"""
    ),
]


DisasterType = Annotated[
    Literal[
        "Flood",
        "Landslide",
        "Snowfall",
        "Earthquake",
        "Cyclone",
        "Heatwave",
        "None",
    ],
    Field(
        description="""
Type of disaster or travel hazard identified.
Use 'None' if no significant hazard exists.
"""
    ),
]


class RiskAssessment(BaseModel):
    risk_detected: bool = Field(
        description="True if any travel-related risk is identified."
    )

    disaster_type: DisasterType

    severity: Severity

    explanation: str = Field(
        description="Brief explanation of why this risk assessment was made."
    )