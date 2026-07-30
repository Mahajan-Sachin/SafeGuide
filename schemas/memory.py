# this file tells is used byy llm to understand whether to keep the memory savve or not for future use


from typing import Annotated, Literal
from pydantic import BaseModel, Field


MemoryCategory = Annotated[
    Literal[
        "Travel",
        "Weather",
        "Health",
        "Disaster",
        "Preference",
        "Resources",
        "Other",
    ],
    Field(
        description="""
Category of the memory:
- Travel: Destination, itinerary, travel dates, accommodation, transport, companions.
- Weather: Weather conditions or forecasts relevant for future travel decisions.
- Health: Medical conditions, allergies, disabilities, medications, or health-related travel needs.
- Disaster: Natural hazards or emergency situations related to a location.
- Preference: User likes, dislikes, preferred activities, budget, food, etc.
- Resources: Important documents, emergency contacts, bookings, or useful travel resources.
- Other: Any important information that does not fit the above categories.
"""
    ),
]


class MemoryDecision(BaseModel):
    should_save: bool = Field(
        description=(
            "True if the user's message contains information that will be useful in future "
            "parts of the conversation or future travel sessions. "
            "False for greetings, casual chat, or temporary information."
        )
    )

    category: MemoryCategory

    key: str = Field(
        description=(
            "A short unique identifier for the memory. "
            "Examples: destination, travel_date, allergy, hotel_name."
        )
    )

    value: str = Field(
        description=(
            "The exact information to remember. "
            "Examples: 'Manali', '15 August 2026', 'Peanut Allergy', 'Hotel Snow View'."
        )
    )

    reason: str = Field(
        description=(
            "A brief explanation for why this information should or should not be stored."
        )
    )
