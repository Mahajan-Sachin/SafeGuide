from pydantic import BaseModel, Field


class TravelLocation(BaseModel):
    city: str = Field(
        description="Name of the city mentioned by the user. Return an empty string if no city is mentioned."
    )


