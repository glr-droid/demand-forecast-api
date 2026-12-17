### Validating the API input: data types, valid ranges and business rules
from pydantic import BaseModel, ConfigDict, Field, model_validator

## Features of one product at the cutoff date
class ProductFeatures(BaseModel):
    
    ## Rejecting fields that are not part of the model (ie. a misspelled feature name)
    model_config = ConfigDict(extra="forbid")

    units_last_1m: float = Field(ge=0, description="Net units sold in the last month")
    units_last_3m: float = Field(ge=0, description="Net units sold in the last 3 months")
    units_last_6m: float = Field(ge=0, description="Net units sold in the last 6 months")
    units_same_q_last_year: float | None = Field(None, ge=0, description="Units sold in the same quarter last year (empty for new products)")
    n_orders_3m: int = Field(ge=0, description="Number of orders in the last 3 months")
    n_customers_3m: int = Field(ge=0, description="Number of customers in the last 3 months")
    avg_qty_per_line_3m: float = Field(ge=0, description="Average quantity per order line in the last 3 months")
    price: float = Field(gt=0, description="Median price (GBP)")
    product_age_days: int = Field(ge=0, description="Days since the first sale")
    days_since_last_sale: int = Field(ge=0, description="Days since the last sale")
    return_rate: float = Field(ge=0, le=1, description="Cancelled units / sold units, between 0 and 1")

    
    ## Business rules that hold for all products in the Assignment #1 data
    @model_validator(mode="after")
    def check_business_rules(self):
        errors = []
        if self.n_customers_3m > self.n_orders_3m:
            errors.append("n_customers_3m cannot be greater than n_orders_3m")
        if self.n_orders_3m == 0:
            if self.units_last_1m > 0 or self.units_last_3m > 0:
                errors.append("units_last_1m and units_last_3m must be 0 when n_orders_3m is 0")
            if self.avg_qty_per_line_3m > 0:
                errors.append("avg_qty_per_line_3m must be 0 when n_orders_3m is 0")
        elif self.days_since_last_sale > 92:
            errors.append("days_since_last_sale cannot be more than 92 when there are orders in the last 3 months")
        if self.days_since_last_sale > self.product_age_days:
            errors.append("days_since_last_sale cannot be greater than product_age_days")
        if errors:
            raise ValueError("; ".join(errors))
        return self
